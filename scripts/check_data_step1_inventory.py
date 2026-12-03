# =============================================================================
# Stage 1 verification script — Wavelet denoising of modulated signals (UAC)
# Folder checked : /content/drive/MyDrive/Shiny
# Outputs saved  : /content/drive/MyDrive/Shiny/results/verification/
#
# Recommended Colab runtime: CPU (standard RAM).
#   Reason: file inspection, metric arithmetic, and PSD plots need no GPU.
#
# Run in Colab cell by cell (each "# %%" block = one cell), or all at once.
# Parts:
#   A. Inventory every file in the Shiny folder (variables, shapes, sampling
#      rates, key parameters found inside MATLAB .m scripts).
#   B. Diagnose the wind-noise record (DC offset, power, PSD, spectrogram).
#   C. Check internal consistency of Tables 1–6 of the manuscript
#      (SNR vs MSE vs PSNR), using only the numbers printed in the paper.
#   D. Recompute SNR / MSE / PSNR from the raw arrays once you map the
#      variable names (filled in after Part A shows what exists).
# =============================================================================

# %% ---------------------------------------------------------------- Setup
# Tested with: Python 3.12, numpy 2.x, scipy 1.17, pandas 3.0, matplotlib 3.10,
# h5py 3.x, soundfile 0.13. Colab versions are printed below for the record.
import os, re, sys, json, math, warnings
import numpy as np
import pandas as pd
import scipy, scipy.io, scipy.signal
import matplotlib
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)   # nothing random here, fixed for completeness

IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")

BASE_DIR = os.environ.get("SHINY_DIR", "/content/drive/MyDrive/Shiny")
OUT_DIR  = os.path.join(BASE_DIR, "results", "verification")
FIG_DIR  = os.path.join(OUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

try:
    import h5py
except ImportError:
    h5py = None
try:
    import soundfile as sf
except ImportError:
    sf = None

versions = {"python": sys.version.split()[0], "numpy": np.__version__,
            "scipy": scipy.__version__, "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
            "h5py": getattr(h5py, "__version__", "not installed"),
            "soundfile": getattr(sf, "__version__", "not installed")}
print("Library versions:", versions)
print("Reading from:", BASE_DIR)
print("Saving to   :", OUT_DIR)

# Figure style: Times New Roman, 300 dpi, colour-blind-safe colours
plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 10, "savefig.dpi": 300})
CB = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]

REPORT = []          # lines collected for verification_report.txt
def log(msg=""):
    print(msg); REPORT.append(str(msg))

def save_fig(fig, name):
    """Save every figure as 300 dpi PNG and vector PDF."""
    fig.savefig(os.path.join(FIG_DIR, name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(FIG_DIR, name + ".pdf"), bbox_inches="tight")
    plt.close(fig)

# %% ------------------------------------------------- Part A: Inventory
# Keywords searched for inside MATLAB scripts (parameters needed in Methods)
PARAM_PATTERNS = [r"\bfs\b|\bFs\b|SampleRate", r"fc\b|carrier", r"wdenoise|wden|wthresh",
                  r"\bcwt\b|icwt|cwtfilterbank", r"amor|morse|bump|Morse|Bump",
                  r"sym\d|db\d|coif\d|bior\d|rbio\d", r"fir1|fir2|designfilt|bandpass",
                  r"Level|level", r"VoicesPerOctave|WaveletParameters", r"sure|SURE|Sure",
                  r"snr|SNR|psnr|PSNR|immse|mse\b|MSE", r"ifft|nfft|cyclic|CP|cp_len",
                  r"audioread|load\(|readmatrix|csvread", r"mean\(|detrend"]

def describe_array(name, a):
    a = np.asarray(a)
    info = {"variable": name, "dtype": str(a.dtype), "shape": str(a.shape)}
    if a.size and np.issubdtype(a.dtype, np.number):
        r = np.real(a).astype(float).ravel()
        info.update({"min": float(np.nanmin(r)), "max": float(np.nanmax(r)),
                     "mean": float(np.nanmean(r)), "is_complex": bool(np.iscomplexobj(a))})
    return info

def load_mat(path):
    """Return {var: array}; handles both v7 (scipy) and v7.3 (HDF5) .mat files."""
    try:
        d = scipy.io.loadmat(path, squeeze_me=True)
        return {k: v for k, v in d.items() if not k.startswith("__")}
    except NotImplementedError:
        if h5py is None:
            raise RuntimeError("v7.3 .mat file: run !pip install h5py")
        out = {}
        with h5py.File(path, "r") as f:
            def visit(n, obj):
                if isinstance(obj, h5py.Dataset):
                    out[n] = np.array(obj).T   # MATLAB is column-major
            f.visititems(visit)
        return out

def load_audio(path):
    if sf is not None:
        x, fs = sf.read(path, always_2d=False)
    else:
        fs, x = scipy.io.wavfile.read(path)
    return np.asarray(x, dtype=float), fs

inventory, variables, scripts = [], [], {}
for root, _, files in os.walk(BASE_DIR):
    if os.path.abspath(root).startswith(os.path.abspath(OUT_DIR)):
        continue                                   # skip our own outputs
    for fn in sorted(files):
        p = os.path.join(root, fn); ext = os.path.splitext(fn)[1].lower()
        inventory.append({"file": os.path.relpath(p, BASE_DIR), "ext": ext,
                          "size_kB": round(os.path.getsize(p) / 1024, 1)})
        try:
            if ext in (".mat", ".fig"):
                for k, v in load_mat(p).items():
                    d = describe_array(k, v); d["file"] = os.path.relpath(p, BASE_DIR)
                    variables.append(d)
            elif ext in (".wav", ".flac"):
                x, fs = load_audio(p)
                d = describe_array("audio", x); d.update(file=os.path.relpath(p, BASE_DIR),
                     fs_Hz=fs, duration_s=round(len(x) / fs, 4))
                variables.append(d)
            elif ext == ".npy":
                d = describe_array("array", np.load(p, allow_pickle=False))
                d["file"] = os.path.relpath(p, BASE_DIR); variables.append(d)
            elif ext in (".csv", ".txt", ".dat") and os.path.getsize(p) < 50e6:
                try:
                    df = pd.read_csv(p, sep=None, engine="python", nrows=5)
                    log(f"\n[{fn}] first rows:\n{df}")
                except Exception:
                    with open(p, errors="ignore") as f:
                        log(f"\n[{fn}] first lines:\n" + "".join(f.readlines()[:15]))
            elif ext in (".xlsx", ".xls"):
                for sh, df in pd.read_excel(p, sheet_name=None, nrows=10).items():
                    log(f"\n[{fn} | sheet {sh}]\n{df}")
            elif ext == ".m":
                with open(p, errors="ignore") as f:
                    scripts[os.path.relpath(p, BASE_DIR)] = f.read()
        except Exception as e:
            log(f"Could not read {fn}: {e}")

inv_df = pd.DataFrame(inventory); var_df = pd.DataFrame(variables)
inv_df.to_csv(os.path.join(OUT_DIR, "A1_file_inventory.csv"), index=False)
var_df.to_csv(os.path.join(OUT_DIR, "A2_variables.csv"), index=False)
log(f"\nFiles found: {len(inv_df)}")
if len(inv_df):
    log(inv_df.to_string(index=False))
if len(var_df):
    log("\nNumeric variables / audio found:")
    log(var_df.to_string(index=False))

# Extract parameter lines from MATLAB scripts (for the Methods section)
param_rows = []
for name, code in scripts.items():
    for ln, line in enumerate(code.splitlines(), 1):
        s = line.strip()
        if not s or s.startswith("%"):
            continue
        for pat in PARAM_PATTERNS:
            if re.search(pat, s):
                param_rows.append({"script": name, "line": ln, "code": s[:160]}); break
par_df = pd.DataFrame(param_rows)
par_df.to_csv(os.path.join(OUT_DIR, "A3_matlab_parameter_lines.csv"), index=False)
log(f"\nMATLAB scripts found: {len(scripts)}; parameter lines saved: {len(par_df)}")

# %% ------------------------------------- Part B: Wind-noise diagnostics
# Set these after reading Part A output if auto-detection picks the wrong item.
NOISE_FILE = None    # e.g. "wind_noise_NIOT.wav"           [CONFIRM]
NOISE_VAR  = None    # variable name if the noise is inside a .mat file
FS_NOISE   = None    # Hz; needed only if the file does not store it [CONFIRM]

def find_noise():
    if NOISE_FILE:
        p = os.path.join(BASE_DIR, NOISE_FILE)
        if p.lower().endswith((".wav", ".flac")):
            return load_audio(p) + (NOISE_FILE,)
        d = load_mat(p); return np.asarray(d[NOISE_VAR], float).ravel(), FS_NOISE, NOISE_FILE
    for _, r in var_df.iterrows() if len(var_df) else []:
        if "noise" in (str(r["file"]) + str(r["variable"])).lower():
            p = os.path.join(BASE_DIR, r["file"])
            if p.lower().endswith((".wav", ".flac")):
                return load_audio(p) + (r["file"],)
            d = load_mat(p); fs = FS_NOISE
            for k in ("fs", "Fs", "FS", "fs_noise"):
                if k in d: fs = float(np.squeeze(d[k]))
            return np.asarray(d[r["variable"]], float).ravel(), fs, r["file"]
    return None, None, None

noise, fs_n, noise_src = find_noise()
if noise is None:
    log("\nPart B: no noise record identified. Set NOISE_FILE / NOISE_VAR and rerun.")
else:
    if noise.ndim > 1:
        noise = noise[:, 0]                        # first channel only
    mean_n = float(np.mean(noise)); pow_n = float(np.mean(noise**2))
    stats = {"source": noise_src, "fs_Hz": fs_n, "samples": int(noise.size),
             "duration_s": noise.size / fs_n if fs_n else None,
             "mean_DC": mean_n, "std": float(np.std(noise)), "mean_square": pow_n,
             "DC_share_of_power_%": 100 * mean_n**2 / pow_n if pow_n else None}
    pd.DataFrame([stats]).to_csv(os.path.join(OUT_DIR, "B1_noise_statistics.csv"), index=False)
    log("\nPart B — noise statistics:"); [log(f"  {k}: {v}") for k, v in stats.items()]
    if stats["DC_share_of_power_%"] and stats["DC_share_of_power_%"] > 5:
        log("  WARNING: DC offset carries >5 % of noise power. Input SNR/MSE in the paper"
            " may be dominated by DC, which the band-pass filter removes trivially.")
    if fs_n:
        t = np.arange(noise.size) / fs_n
        fig, ax = plt.subplots(3, 1, figsize=(7, 7.5))
        ax[0].plot(t, noise, color=CB[0], lw=0.4)
        ax[0].axhline(mean_n, color=CB[1], ls="--", lw=1, label=f"mean = {mean_n:.3g}")
        ax[0].set(xlabel="Time (s)", ylabel="Amplitude (arb. units)"); ax[0].legend()
        f, P = scipy.signal.welch(noise - mean_n, fs=fs_n, nperseg=min(4096, noise.size))
        ax[1].semilogx(f[1:], 10*np.log10(P[1:] + 1e-30), color=CB[0])
        ax[1].set(xlabel="Frequency (Hz)", ylabel="PSD (dB re 1 unit²/Hz)")
        ax[1].grid(True, which="both", alpha=0.3)
        fs_, ts_, S = scipy.signal.spectrogram(noise - mean_n, fs=fs_n, nperseg=512)
        im = ax[2].pcolormesh(ts_, fs_ / 1e3, 10*np.log10(S + 1e-30), shading="auto",
                              cmap="viridis")
        ax[2].set(xlabel="Time (s)", ylabel="Frequency (kHz)")
        fig.colorbar(im, ax=ax[2], label="dB")
        fig.tight_layout(); save_fig(fig, "B_noise_time_psd_spectrogram")
        pd.DataFrame({"f_Hz": f, "PSD": P}).to_csv(
            os.path.join(OUT_DIR, "B2_noise_psd.csv"), index=False)
        log("  Note: PSD is uncalibrated. Hydrophone sensitivity is needed for dB re 1 µPa²/Hz.")

# %% --------------------------- Part C: Consistency of manuscript tables
# Values copied exactly as printed in paper_3_4. MSE kept as strings so the
# rounding precision of each printed value is known.
TABLES = {
 "T1 AM real":     dict(inp=(-9.0341, "6.012572e-04", -1.7700), rows=[
     ("sym8", 6.76, "1.58e-05", 14.02), ("db8", 6.91, "1.52e-05", 14.18),
     ("coif5", 6.98, "1.50e-05", 14.25), ("bior4.4", 6.91, "1.52e-05", 14.17),
     ("rbio6.8", 6.95, "1.51e-05", 14.21)]),
 "T2 AM complex":  dict(inp=(-9.0341, "6.012572e-04", -1.77), rows=[
     ("Morse", 9.25, "8.91e-06", 16.51), ("Morlet", 7.15, "1.44e-05", 14.42),
     ("Bump", 10.01, "7.48e-06", 17.27)]),
 "T3 BPSK real":   dict(inp=(-10.8006, "0.00060122", -7.7903), rows=[
     ("sym8", 8.956, "6.35e-06", 11.966), ("db8", 9.193, "4.78e-06", 13.203),
     ("coif5", 9.053, "6.21e-06", 12.063), ("bior4.4", 6.998, "9.98e-06", 10.008),
     ("rbio6.8", 8.098, "7.74e-06", 11.108)]),
 "T4 BPSK complex": dict(inp=(-10.8006, "0.00060122", -7.7903), rows=[
     ("Morse", 9.277, "5.90e-06", 12.28), ("Morlet", 9.916, "5.09e-06", 12.927),
     ("Bump", 9.652, "5.41e-06", 12.662)]),
 "T5 OFDM real":   dict(inp=(-13.695, "0.025821", 6.973), rows=[
     ("db4", 10.018, "0.000003", 21.129), ("sym4", 9.949, "0.000003", 21.059),
     ("coif5", 11.660, "0.000002", 22.770), ("bior3.5", 10.699, "0.000002", 21.810),
     ("rbio4.4", 10.677, "0.000002", 21.787)]),
 "T6 OFDM complex": dict(inp=(-13.695, "0.025821", 6.973), rows=[
     ("AMOR", 5.847, "0.000287", 26.515), ("MORSE", 8.010, "0.000174", 28.678),
     ("BUMP", 6.819, "0.000229", 27.487)]),
}

def half_unit(s):
    """Half of the last printed digit of a number string (rounding bound)."""
    s = s.lower(); exp = 0
    if "e" in s:
        s, e = s.split("e"); exp = int(e)
    dec = len(s.split(".")[1]) if "." in s else 0
    return 0.5 * 10 ** (exp - dec)

TOL_DB = 0.02   # allowance for rounding of the printed SNR/PSNR values
rows_out = []
for tname, T in TABLES.items():
    snr_in, mse_in_s, psnr_in = T["inp"]; mse_in = float(mse_in_s)
    Ps   = mse_in * 10 ** (snr_in / 10)     # clean-signal power implied by input row
    Pk2  = mse_in * 10 ** (psnr_in / 10)    # peak² implied by input row
    for w, snr, mse_s, psnr in T["rows"]:
        mse = float(mse_s); h = half_unit(mse_s)
        lo, hi = 10*np.log10(Ps / (mse + h)), 10*np.log10(Ps / max(mse - h, 1e-30))
        plo, phi = 10*np.log10(Pk2 / (mse + h)), 10*np.log10(Pk2 / max(mse - h, 1e-30))
        snr_ok  = lo - TOL_DB <= snr <= hi + TOL_DB
        psnr_ok = plo - TOL_DB <= psnr <= phi + TOL_DB
        rows_out.append({"table": tname, "wavelet": w,
            "SNR_reported_dB": snr, "SNR_implied_by_MSE_dB": round(10*np.log10(Ps/mse), 3),
            "SNR_range_from_MSE_rounding": f"{lo:.2f} to {hi:.2f}",
            "SNR_consistent": snr_ok,
            "PSNR_reported_dB": psnr, "PSNR_implied_by_MSE_dB": round(10*np.log10(Pk2/mse), 3),
            "PSNR_consistent": psnr_ok,
            "PSNR_minus_SNR_dB": round(psnr - snr, 3),
            "input_PSNR_minus_SNR_dB": round(psnr_in - snr_in, 3)})
chk = pd.DataFrame(rows_out)
chk.to_csv(os.path.join(OUT_DIR, "C1_table_consistency.csv"), index=False)
log("\nPart C — rows that fail the SNR–MSE–PSNR consistency check:")
bad = chk[~(chk.SNR_consistent & chk.PSNR_consistent)]
log(bad[["table", "wavelet", "SNR_reported_dB", "SNR_implied_by_MSE_dB",
         "PSNR_reported_dB", "PSNR_implied_by_MSE_dB", "PSNR_minus_SNR_dB",
         "input_PSNR_minus_SNR_dB"]].to_string(index=False) if len(bad) else "  none")

# %% ------------------------- Part D: Recompute metrics from raw arrays
# Fill this map after Part A lists the variables. Leave None where absent.
# Metric definitions used here (confirm they match the MATLAB code):
#   MSE  = mean((s - ŝ)²)
#   SNR  = 10·log10( Σ s² / Σ (s - ŝ)² )          (dB)
#   PSNR = 10·log10( max|s|² / MSE )              (dB), s = clean reference
VARIABLE_MAP = {
    # "AM": {"file": "AM_results.mat", "clean": "x_clean", "noisy": "x_noisy",
    #        "filtered": "x_bp",            # band-pass output only (baseline)
    #        "denoised": {"coif5": "y_coif5", "bump": "y_bump"}},
}

def metrics(s, s_hat):
    s = np.real(np.asarray(s, float)).ravel(); s_hat = np.real(np.asarray(s_hat, float)).ravel()
    n = min(s.size, s_hat.size); s, s_hat = s[:n], s_hat[:n]
    e = s - s_hat; mse = float(np.mean(e**2))
    return {"MSE": mse,
            "SNR_dB": 10*np.log10(np.sum(s**2) / np.sum(e**2)),
            "PSNR_dB": 10*np.log10(np.max(np.abs(s))**2 / mse)}

d_rows = []
for mod, m in VARIABLE_MAP.items():
    d = load_mat(os.path.join(BASE_DIR, m["file"])); s = d[m["clean"]]
    cases = {"input (noisy)": m.get("noisy"), "band-pass only": m.get("filtered")}
    cases.update({f"denoised: {k}": v for k, v in m.get("denoised", {}).items()})
    for label, var in cases.items():
        if var is None or var not in d:
            continue
        r = metrics(s, d[var]); r.update(modulation=mod, case=label); d_rows.append(r)
        if label == "input (noisy)":               # DC-offset effect on input metrics
            x = np.asarray(d[var], float).ravel(); n = np.asarray(s, float).ravel()
            k = min(x.size, n.size); noise_only = x[:k] - n[:k]
            r2 = metrics(n[:k], n[:k] + noise_only - noise_only.mean())
            r2.update(modulation=mod, case="input, noise DC removed"); d_rows.append(r2)
if d_rows:
    dfD = pd.DataFrame(d_rows)[["modulation", "case", "SNR_dB", "MSE", "PSNR_dB"]]
    dfD.to_csv(os.path.join(OUT_DIR, "D1_recomputed_metrics.csv"), index=False)
    log("\nPart D — recomputed metrics:"); log(dfD.to_string(index=False))
else:
    log("\nPart D skipped: fill VARIABLE_MAP after reviewing Part A, then rerun this cell.")

# %% ------------------------------------------------------- Save report
with open(os.path.join(OUT_DIR, "verification_report.txt"), "w") as f:
    f.write("Library versions: " + json.dumps(versions) + "\n\n" + "\n".join(REPORT))
print("\nAll outputs saved in", OUT_DIR)
print("Reminder: after saving, use Runtime > Disconnect and delete runtime.")
