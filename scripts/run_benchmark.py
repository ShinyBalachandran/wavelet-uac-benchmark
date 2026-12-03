# =============================================================================
# Stage 2b FINAL — Real-noise benchmark, final manuscript numbers (N_SEG = 100)
# Question: does wavelet-domain denoising add value beyond band-pass filtering
#           for AM, BPSK and OFDM signals in real underwater ambient noise?
#
# Recommended Colab runtime: CPU, standard RAM (uses all CPU cores via joblib).
#   Reason: 1-D signals of 3200 samples; no GPU benefit. Expected time with
#   N_SEG = 100: about 2–2.5 h (the N_SEG = 30 run took 34 min). Results are
#   checkpointed after every noise type × modulation, so a disconnect is safe:
#   simply rerun the notebook and finished blocks are skipped.
# Changes from the N_SEG = 30 run: N_SEG = 100; new output folder; AM pass-band
#   widened to 1–9 kHz; sensitivity at −10 and 0 dB; fixed-method analysis
#   (CWT-Bump vs one globally chosen real wavelet); crossover heatmaps;
#   key_numbers.json for the manuscript text.
#
# Outputs: /content/drive/MyDrive/Shiny/results/stage2b/
#   T1_noise_characterisation.csv     → Section 3 table (noise types)
#   T2_<MOD>_<noise>_<SNR>dB.csv      → per-modulation method tables (mean ± std)
#   T3_gain_over_bandpass.csv         → main result table (SI-SNR gain, 95 % CI, Holm p)
#   T4_sensitivity.csv                → threshold rule / noise estimate / level
#   gains_all_snr.csv, summary_mean_std.csv, raw_results.csv
#   identity_check.csv                → zero-threshold perfect-reconstruction check
#   figures/ (300 dpi PNG + vector PDF):
#     Fig_noise_PSD, Fig_output_SISNR_vs_inband_SNR, Fig_output_SNR_vs_inband_SNR,
#     Fig_gain_over_bandpass (SI-SNR),
#     Fig_BER_vs_inband_SNR, Fig_time_domain_<MOD>
#   config_and_versions.json
# =============================================================================

# %% ------------------------------------------------------------------ Setup
# !pip install -q PyWavelets
import os, sys, json, time, warnings
import numpy as np, pandas as pd, scipy, scipy.io, scipy.signal, scipy.stats
import pywt, joblib, matplotlib
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
warnings.filterwarnings("ignore")

if "google.colab" in sys.modules:
    from google.colab import drive
    drive.mount("/content/drive")

BASE_DIR = os.environ.get("SHINY_DIR", "/content/drive/MyDrive/Shiny" if "google.colab" in sys.modules else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
OUT_DIR  = os.environ.get("OUT_DIR", os.path.join(BASE_DIR, "results", "stage2b_final"))
FIG_DIR  = os.path.join(OUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

CFG = dict(
    SEED=42, FS=32_000, SEG_DUR=0.1,
    N_SEG=100,                              # test segments per noise × SNR (final run)
    N_JOBS=-1,                              # all CPU cores
    SNR_LIST=[-20, -15, -10, -5, 0, 5],     # INPUT SNR (dB), see SNR_DEF
    SNR_DEF="inband",                       # "inband": noise power measured after the
    #   band-pass filter, so the filter's out-of-band gain is NOT counted as input
    #   improvement; "fullband": noise power over the whole recorded band
    SNR_TABLE=-10,
    # label: (file, variable for .mat or None, native fs from the data sheet)
    NOISE_SOURCES={
        "Wind 1":  ("wind_data_1.mat", "data_1", 25_000),
        "Wind 2":  ("wind_data_2.mat", "data_2", 25_000),
        "Rain 1":  ("Rain event noise record_25kHzsampling.wav", None, 25_000),
        "Rain 2":  ("Rain_2.wav", None, 50_000),
        "Vessel":  ("Vessel.wav", None, 50_000),
        "Ship/biological": ("Ship_Bio.wav", None, 25_000),   # 0.40 % samples clipped
        "Shackle": ("Ambient_shackle_Noise.mat", "AmbientNoise", 50_000),
    },
    # Excluded: winddata3.mat (correlated with the rain record; DC 2.41),
    #           Pinger noise data.txt (man-made tonal source), data100–113.wav
    #           (undocumented). Re-include only after the data provider confirms.
    AMP=0.01, FC=5_000,
    AM_FM=1_000,                            # [CONFIRM] AM rectangular gating rate (Hz)
    BPSK_RB=1_000,                          # [CONFIRM] bit rate (bit/s)
    OFDM_NFFT=256, OFDM_CP=64, OFDM_BAND=(4_000, 6_000),   # [CONFIRM] band
    BANDPASS={"AM": (1_000, 9_000),        # widened from 2–8 kHz: the gated AM signal
              "BPSK": (3_000, 7_000),      #   lost energy in the N_SEG = 30 run [CONFIRM]
              "OFDM": (3_500, 6_500)},
    FIR_TAPS=129,                           # Hamming-window FIR, zero-phase (filtfilt)
    REAL_WAVELETS=["sym8", "db8", "coif5", "bior4.4", "rbio6.8"],
    DWT_LEVEL=5,                            # approximation band 0–500 Hz left untouched
    CWT_WAVELETS={"Morse": dict(gamma=3, beta=20), "Morlet": dict(w0=6.0),
                  "Bump": dict(mu=5.0, sigma=0.6)},
    CWT_FMIN=500, CWT_FMAX=15_000, CWT_NV=16,  # 0–500 Hz left untouched, as for DWT
    RULE="sure_soft",                       # main analysis: SURE + soft thresholding
    NOISE_SIGMA="reference",                # σ from a noise-only reference segment
    SENS_RULES=["sure_soft", "universal_soft", "universal_hard"],
    SENS_SIGMA=["reference", "mad_finest"],
    SENS_LEVELS=[3, 5, 7],
    SENS_NOISE="Wind 1",
    SENS_SNRS=[-10, 0],                     # sensitivity at a losing and a gaining SNR
    FIXED_COMPLEX="CWT-Bump",               # fixed-method analysis (no per-cell selection)
)
FS = CFG["FS"]; N = int(FS * CFG["SEG_DUR"]); t = np.arange(N) / FS
MODS = ["AM", "BPSK", "OFDM"]

versions = {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
            "pandas": pd.__version__, "pywavelets": pywt.__version__,
            "joblib": joblib.__version__, "matplotlib": matplotlib.__version__}
with open(os.path.join(OUT_DIR, "config_and_versions.json"), "w") as f:
    json.dump({"config": CFG, "versions": versions}, f, indent=2, default=str)
print(versions)

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 10, "savefig.dpi": 300})
CB = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000"]
LS = ["-", "--", "-.", ":", "-", "--", "-."]

def save_fig(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"{name}.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)

# %% ------------------------------------------------- Filters (needed below)
FIR = {m: scipy.signal.firwin(CFG["FIR_TAPS"], b, pass_zero=False, fs=FS)
       for m, b in CFG["BANDPASS"].items()}
def bandpass(x, mod):
    return scipy.signal.filtfilt(FIR[mod], [1.0], x)

# %% --------------------------------------------- Load, resample, characterise
def load_source(fname, var, fs_doc):
    p = os.path.join(BASE_DIR, fname)
    if fname.lower().endswith(".wav"):
        import soundfile as sf
        x, fs = sf.read(p, always_2d=True); x = x[:, 0]
        if int(fs) != fs_doc:
            print(f"  WARNING {fname}: file header {fs} Hz ≠ data sheet {fs_doc} Hz; header used")
        fs = int(fs)
    else:
        x = scipy.io.loadmat(p, squeeze_me=True)[var]; fs = fs_doc
    x = np.asarray(x, float).ravel(); x = x - x.mean()
    g = np.gcd(FS, fs)
    y = scipy.signal.resample_poly(x, FS // g, fs // g)
    return y - y.mean(), fs, x.size / fs

RECORDS, TEST, REF, char_rows = {}, {}, {}, []
for i, (lab, (fname, var, fs_doc)) in enumerate(CFG["NOISE_SOURCES"].items()):
    y, fs_nat, dur = load_source(fname, var, fs_doc)
    RECORDS[lab] = y
    nseg = len(y) // N
    starts = np.random.default_rng([CFG["SEED"], i]).choice(nseg, 2 * CFG["N_SEG"],
                                                            replace=False) * N
    segs = np.stack([y[s:s + N] - y[s:s + N].mean() for s in starts])
    TEST[lab], REF[lab] = segs[:CFG["N_SEG"]], segs[CFG["N_SEG"]:]
    f, P = scipy.signal.welch(y, fs=FS, nperseg=8192)
    row = {"Noise": lab, "File": fname, "Native fs (kHz)": fs_nat / 1e3,
           "Duration (s)": round(dur, 1), "Segments available": nseg,
           "Excess kurtosis": float(scipy.stats.kurtosis(y)),
           "Segment power spread (dB, std)": float(np.std(10 * np.log10(
               np.mean(y[:nseg * N].reshape(nseg, N) ** 2, axis=1) + 1e-30)))}
    for m, (lo, hi) in CFG["BANDPASS"].items():
        band = (f >= lo) & (f <= hi)
        row[f"Power in {m} band (%)"] = 100 * np.trapezoid(P[band], f[band]) / np.trapezoid(P, f)
    char_rows.append(row)
    print(f"{lab}: {dur:.1f} s at {fs_nat/1e3:g} kHz → {nseg} segments")
char = pd.DataFrame(char_rows)
char.to_csv(os.path.join(OUT_DIR, "T1_noise_characterisation.csv"), index=False)
print(char.round(3).to_string(index=False))

fig, ax = plt.subplots(figsize=(7, 4))
for i, (lab, y) in enumerate(RECORDS.items()):
    f, P = scipy.signal.welch(y, fs=FS, nperseg=8192)
    ax.semilogx(f[1:], 10 * np.log10(P[1:] / np.trapezoid(P, f)), color=CB[i],
                ls=LS[i], lw=1.1, label=lab)
for m, c in zip(MODS, ["#BBBBBB", "#999999", "#777777"]):
    lo, hi = CFG["BANDPASS"][m]; ax.axvspan(lo, hi, color=c, alpha=0.15)
ax.text(5_000, 0.97, "Signal pass-bands", transform=ax.get_xaxis_transform(),
        ha="center", va="top", fontsize=8)
ax.set(xlabel="Frequency (Hz)", ylabel="Normalised PSD (dB re total power/Hz)",
       xlim=(10, FS / 2))
ax.grid(True, which="both", alpha=0.3)
ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
fig.tight_layout(); save_fig(fig, "Fig_noise_PSD")

# %% ----------------------------------------------------------- Signals
def gen_am(rng):
    m = np.sign(np.sin(2 * np.pi * CFG["AM_FM"] * t + rng.uniform(0, 2 * np.pi))); m[m == 0] = 1
    return CFG["AMP"] / 2 * (1 + m) * np.cos(2 * np.pi * CFG["FC"] * t), None

def gen_bpsk(rng):
    spb = FS // CFG["BPSK_RB"]; bits = rng.integers(0, 2, N // spb)
    return CFG["AMP"] * np.repeat(2 * bits - 1, spb) * np.cos(2 * np.pi * CFG["FC"] * t), bits

nfft, ncp = CFG["OFDM_NFFT"], CFG["OFDM_CP"]
OFDM_BINS = np.arange(int(np.ceil(CFG["OFDM_BAND"][0] / (FS / nfft))),
                      int(np.floor(CFG["OFDM_BAND"][1] / (FS / nfft))) + 1)
N_SYM = N // (nfft + ncp)

def gen_ofdm(rng):
    bits = rng.integers(0, 2, (N_SYM, len(OFDM_BINS), 2))
    q = ((2 * bits[..., 0] - 1) + 1j * (2 * bits[..., 1] - 1)) / np.sqrt(2)
    out = []
    for k in range(N_SYM):
        X = np.zeros(nfft, complex); X[OFDM_BINS] = q[k]; X[-OFDM_BINS] = np.conj(q[k])
        x = np.real(np.fft.ifft(X)); out.append(np.r_[x[-ncp:], x])
    L = N_SYM * (nfft + ncp); s = np.zeros(N); s[:L] = np.concatenate(out)
    return s * (CFG["AMP"] / np.sqrt(2)) / np.sqrt(np.mean(s[:L] ** 2)), bits

GEN = {"AM": gen_am, "BPSK": gen_bpsk, "OFDM": gen_ofdm}

def ber_bpsk(y, bits):
    spb = FS // CFG["BPSK_RB"]; L = len(bits) * spb
    z = (y[:L] * np.cos(2 * np.pi * CFG["FC"] * t[:L])).reshape(len(bits), spb).sum(1)
    return np.mean((z > 0).astype(int) != bits)

def ber_ofdm(y, bits):
    L = nfft + ncp; err = 0
    for k in range(N_SYM):
        Y = np.fft.fft(y[k * L + ncp:(k + 1) * L])[OFDM_BINS]
        err += np.sum((Y.real > 0) != bits[k, :, 0]) + np.sum((Y.imag > 0) != bits[k, :, 1])
    return err / bits.size

BER = {"AM": None, "BPSK": ber_bpsk, "OFDM": ber_ofdm}

def snr_db(ref, y):
    return 10 * np.log10(np.sum(ref ** 2) / np.sum((ref - y) ** 2))

def si_snr(s, y):
    """Scale-invariant SNR via correlation ρ: SI-SNR = 10 log10(ρ² / (1 − ρ²)).
    A zero or uncorrelated output gives ρ ≈ 0 → very low SI-SNR (floor −60 dB),
    so suppressing the whole signal cannot appear as a 'gain'."""
    ny = np.linalg.norm(y)
    rho = 0.0 if ny < 1e-15 else float(np.dot(s, y) / (np.linalg.norm(s) * ny))
    return rho, 10 * np.log10(max(rho ** 2, 1e-6) / max(1 - rho ** 2, 1e-12))

def metrics(s, s_bp, y):
    mse = np.mean((s - y) ** 2); rho, si = si_snr(s, y)
    return dict(SNR=snr_db(s, y), SI_SNR=si, rho=rho, MSE=mse,
                PSNR=10 * np.log10(np.max(np.abs(s)) ** 2 / mse),
                SNR_vs_bandlimited_clean=snr_db(s_bp, y))
# SNR = 10 log10(Σ s² / Σ (s − ŝ)²); MSE = mean((s − ŝ)²); PSNR = 10 log10(max|s|² / MSE)
# SNR_vs_bandlimited_clean uses the band-passed clean signal as reference (removes the
# fidelity ceiling caused by the filter cutting the signal's own out-of-band energy).

# %% --------------------------------------------------- Thresholding rules
def sure_threshold(c):
    a = np.sort(np.abs(c)) ** 2; n = a.size; k = np.arange(n)
    risk = n - 2 * (k + 1) + np.cumsum(a) + (n - k - 1) * a
    return np.sqrt(a[np.argmin(risk)])

def unit_lambda(c, rule):
    if rule == "none": return 0.0
    if rule.startswith("sure"): return sure_threshold(c)
    return np.sqrt(2 * np.log(c.size))                      # universal threshold

def mad_sigma(c):
    return np.median(np.abs(c)) / 0.6745 + 1e-30

def shrink_real(c, lam, rule):
    if rule.endswith("hard"): return c * (np.abs(c) > lam)
    return np.sign(c) * np.maximum(np.abs(c) - lam, 0)

def shrink_bands(co, co_ref, rule, sigma_mode):
    for i in range(1, len(co)):                              # index 0 = approximation
        s = (mad_sigma(co_ref[i]) if sigma_mode == "reference" else
             mad_sigma(co[-1]) if sigma_mode == "mad_finest" else mad_sigma(co[i]))
        co[i] = shrink_real(co[i], s * unit_lambda(co[i] / s, rule), rule)
    return co

def dwt_denoise(x, nref, w, rule, sigma_mode, L):
    L = min(L, pywt.dwt_max_level(len(x), pywt.Wavelet(w).dec_len))
    dec = lambda v: pywt.wavedec(v, w, level=L, mode="periodization")
    return pywt.waverec(shrink_bands(dec(x), dec(nref), rule, sigma_mode), w,
                        mode="periodization")[:len(x)]

def swt_denoise(x, nref, w, rule, sigma_mode, L):
    dec = lambda v: pywt.swt(v, w, level=L, trim_approx=True, norm=True)
    return pywt.iswt(shrink_bands(dec(x), dec(nref), rule, sigma_mode), w, norm=True)

# ---- Analytic CWT, frequency-domain definitions (L1 normalisation)
def psi_hat(name, w):
    p = CFG["CWT_WAVELETS"][name]; out = np.zeros_like(w); pos = w > 0
    if name == "Morse":
        g, b = p["gamma"], p["beta"]
        out[pos] = 2 * (np.e * g / b) ** (b / g) * w[pos] ** b * np.exp(-w[pos] ** g)
    elif name == "Morlet":
        out[pos] = 2 * np.exp(-(w[pos] - p["w0"]) ** 2 / 2)
    else:
        u = (w - p["mu"]) / p["sigma"]; m = pos & (np.abs(u) < 1)
        out[m] = 2 * np.exp(1 - 1 / (1 - u[m] ** 2))
    return out

def peak_w(name):
    p = CFG["CWT_WAVELETS"][name]
    return {"Morse": lambda: (p["beta"] / p["gamma"]) ** (1 / p["gamma"]),
            "Morlet": lambda: p["w0"], "Bump": lambda: p["mu"]}[name]()

CWT_CACHE = {}
for nm in CFG["CWT_WAVELETS"]:
    nf = int(np.ceil(CFG["CWT_NV"] * np.log2(CFG["CWT_FMAX"] / CFG["CWT_FMIN"])))
    fr = CFG["CWT_FMIN"] * 2 ** (np.arange(nf + 1) / CFG["CWT_NV"])
    a = peak_w(nm) * FS / (2 * np.pi * fr)
    ww = np.linspace(1e-6, 60, 600_000)
    CWT_CACHE[nm] = (a, np.trapezoid(psi_hat(nm, ww) / ww, ww))

def cwt(x, name):
    pad = len(x) // 2; xp = np.pad(x, pad, mode="reflect")
    w = 2 * np.pi * np.fft.fftfreq(len(xp)); a = CWT_CACHE[name][0]
    W = np.fft.ifft(np.fft.fft(xp)[None, :] * psi_hat(name, a[:, None] * w[None, :]), axis=1)
    return W[:, pad:pad + len(x)]

def icwt(W, name):
    a, C = CWT_CACHE[name]
    return (2 / C) * np.real(np.sum(W * np.abs(np.gradient(np.log(a)))[:, None], axis=0))

def cwt_denoise(x, nref, name, rule, sigma_mode, L=None):
    W = cwt(x, name); residual = x - icwt(W, name)       # part outside the scale range
    st = lambda M, i: np.r_[M[i].real, M[i].imag]
    if sigma_mode == "reference":
        R = cwt(nref, name); sig = [mad_sigma(st(R, i)) for i in range(W.shape[0])]
    elif sigma_mode == "mad_finest":
        a = CWT_CACHE[name][0]; s0 = mad_sigma(np.r_[st(W, 0), st(W, 1)])
        sig = list(s0 * np.sqrt(a[0] / a))
    else:
        sig = [mad_sigma(st(W, i)) for i in range(W.shape[0])]
    for i in range(W.shape[0]):
        lam = sig[i] * unit_lambda(st(W, i) / sig[i], rule); mag = np.abs(W[i])
        W[i] *= (mag > lam) if rule.endswith("hard") else np.maximum(mag - lam, 0) / (mag + 1e-30)
    return icwt(W, name) + residual       # untouched residual: identity at zero threshold

METHODS = ([("DWT", w, "real") for w in CFG["REAL_WAVELETS"]] +
           [("SWT", w, "real") for w in CFG["REAL_WAVELETS"]] +
           [("CWT", n, "complex") for n in CFG["CWT_WAVELETS"]])
FUN = {"DWT": dwt_denoise, "SWT": swt_denoise, "CWT": cwt_denoise}

def denoise(x, nref, fam, w, rule=None, sigma_mode=None, L=None):
    return FUN[fam](x, nref, w, rule or CFG["RULE"], sigma_mode or CFG["NOISE_SIGMA"],
                    L or CFG["DWT_LEVEL"])

# %% ------------------------------------- Identity check (zero threshold)
ident = []
for mod in MODS:
    s, _ = GEN[mod](np.random.default_rng(0))
    for fam, w, _ in METHODS:
        y = denoise(s, s, fam, w, rule="none")
        ident.append(dict(mod=mod, method=f"{fam}-{w}",
                          max_abs_error=float(np.max(np.abs(y - s))),
                          rel_error_pct=100 * np.linalg.norm(y - s) / np.linalg.norm(s)))
ident = pd.DataFrame(ident); ident.to_csv(os.path.join(OUT_DIR, "identity_check.csv"), index=False)
print("Max relative reconstruction error (%):", ident.rel_error_pct.max())

# %% ---------------------------------------------------------- Experiment
def scale_gain(s, n, mod, snr_in):
    pn = np.mean(bandpass(n, mod) ** 2) if CFG["SNR_DEF"] == "inband" else np.mean(n ** 2)
    return np.sqrt(np.mean(s ** 2) / (pn * 10 ** (snr_in / 10)))

def make_trial(lab, mod, snr_in, k):
    rng = np.random.default_rng([CFG["SEED"], k, CFG["SNR_LIST"].index(snr_in), MODS.index(mod)])
    s, bits = GEN[mod](rng)
    g = scale_gain(s, TEST[lab][k], mod, snr_in)
    x = s + g * TEST[lab][k]
    return s, bits, x, bandpass(x, mod), bandpass(s, mod), g * REF[lab][k]

def run_trial(lab, mod, snr_in, k):
    s, bits, x, xb, s_bp, nref = make_trial(lab, mod, snr_in, k)
    nref_bp = bandpass(nref, mod)
    base = dict(noise=lab, mod=mod, snr_in=snr_in, seg=k,
                snr_full=snr_db(s, x))                    # actual full-band input SNR
    rows = []
    def add(cond, fam, w, dom, y):
        rows.append({**base, "condition": cond, "family": fam, "wavelet": w, "domain": dom,
                     **metrics(s, s_bp, y), "BER": BER[mod](y, bits) if BER[mod] else np.nan})
    add("Input", "-", "-", "-", x)
    add("Band-pass only", "-", "-", "-", xb)
    for fam, w, dom in METHODS:
        add("BP + wavelet", fam, w, dom, denoise(xb, nref_bp, fam, w))
        add("Wavelet only", fam, w, dom, denoise(x, nref, fam, w))
    return rows

RAW = os.path.join(OUT_DIR, "raw_results.csv")
results = pd.read_csv(RAW).to_dict("records") if os.path.exists(RAW) else []
done = {(r["noise"], r["mod"]) for r in results}
t0 = time.time()
for lab in CFG["NOISE_SOURCES"]:
    for mod in MODS:
        if (lab, mod) in done:
            print("skip (checkpoint):", lab, mod); continue
        out = Parallel(n_jobs=CFG["N_JOBS"])(delayed(run_trial)(lab, mod, snr, k)
                                             for snr in CFG["SNR_LIST"]
                                             for k in range(CFG["N_SEG"]))
        results += [r for rows in out for r in rows]
        pd.DataFrame(results).to_csv(RAW, index=False)
        print(f"{lab} | {mod} done — {time.time() - t0:.0f} s")
df = pd.DataFrame(results)
df["label"] = np.where(df.family == "-", df.condition,
                       df.condition + ": " + df.family + "-" + df.wavelet)

# %% ------------------------------------------------- Summaries and tables
KEYS = ["noise", "mod", "snr_in"]
agg = (df.groupby(KEYS + ["condition", "family", "wavelet", "domain", "label"])
         .agg(**{f"{m}_{s}": (m, s) for m in ["SNR", "SI_SNR", "rho", "MSE", "PSNR", "BER",
                                              "SNR_vs_bandlimited_clean", "snr_full"]
                 for s in ["mean", "std"]}, n=("SNR", "size")).reset_index())
agg.to_csv(os.path.join(OUT_DIR, "summary_mean_std.csv"), index=False)

prim = list(CFG["NOISE_SOURCES"])[0]
for mod in MODS:
    tb = agg[(agg.noise == prim) & (agg["mod"] == mod) & (agg.snr_in == CFG["SNR_TABLE"])]
    tab = pd.DataFrame({"Condition": tb.condition,
        "Method": np.where(tb.family == "-", "-", tb.family + "-" + tb.wavelet),
        "Output SNR (dB)": [f"{a:.2f} ± {b:.2f}" for a, b in zip(tb.SNR_mean, tb.SNR_std)],
        "SI-SNR (dB)": [f"{a:.2f} ± {b:.2f}" for a, b in zip(tb.SI_SNR_mean, tb.SI_SNR_std)],
        "MSE": [f"{a:.3e} ± {b:.1e}" for a, b in zip(tb.MSE_mean, tb.MSE_std)],
        "PSNR (dB)": [f"{a:.2f} ± {b:.2f}" for a, b in zip(tb.PSNR_mean, tb.PSNR_std)]})
    if mod != "AM":
        tab["BER"] = [f"{a:.4f} ± {b:.4f}" for a, b in zip(tb.BER_mean, tb.BER_std)]
    tab.to_csv(os.path.join(OUT_DIR, f"T2_{mod}_{prim.replace(' ', '')}_{CFG['SNR_TABLE']}dB.csv"),
               index=False)

# Gain over band-pass, per segment (paired), for the best real and best complex
# wavelet. "Best" and the primary gain use SI-SNR (immune to signal suppression);
# the plain-SNR gain and the BER change of the same method are reported alongside.
bpi = df[df.condition == "Band-pass only"].set_index(KEYS + ["seg"])
def best_label(sub, dom):
    return sub[sub.domain == dom].groupby("label").SI_SNR.mean().idxmax()

def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (m - r) * p[i])); adj[i] = run
    return adj

grows = []
for (lab, mod, snr), sub in df.groupby(KEYS):
    for cond in ["BP + wavelet", "Wavelet only"]:
        sc = sub[sub.condition == cond]
        rec = dict(noise=lab, mod=mod, snr_in=snr, condition=cond)
        series = {}
        for dom in ["real", "complex"]:
            lb = best_label(sc, dom)
            v = sc[sc.label == lb].set_index("seg").sort_index()
            b = bpi.loc[(lab, mod, snr)].sort_index()
            gain = v.SI_SNR.values - b.SI_SNR.values
            ci = scipy.stats.t.ppf(0.975, len(gain) - 1) * gain.std(ddof=1) / np.sqrt(len(gain))
            rec.update({f"best_{dom}": lb.split(": ")[1], f"gain_{dom}_dB": gain.mean(),
                        f"gain_{dom}_CI95": ci,
                        f"SNR_gain_{dom}_dB": (v.SNR.values - b.SNR.values).mean(),
                        f"BER_change_{dom}": (v.BER.values - b.BER.values).mean()})
            series[dom] = v.SI_SNR.values
        d = series["complex"] - series["real"]
        rec["complex_minus_real_dB"] = d.mean()
        try: rec["p_wilcoxon"] = scipy.stats.wilcoxon(series["complex"], series["real"]).pvalue
        except ValueError: rec["p_wilcoxon"] = 1.0
        grows.append(rec)
gains = pd.DataFrame(grows)
gains["p_holm"] = holm(gains.p_wilcoxon.values)
for dom in ["real", "complex"]:
    gains[f"sig_pos_{dom}"] = gains[f"gain_{dom}_dB"] > gains[f"gain_{dom}_CI95"]
    gains[f"sig_neg_{dom}"] = -gains[f"gain_{dom}_dB"] > gains[f"gain_{dom}_CI95"]
gains.to_csv(os.path.join(OUT_DIR, "gains_all_snr.csv"), index=False)
for snr_t in sorted({CFG["SNR_TABLE"], 0}):
    gains[gains.snr_in == snr_t].to_csv(
        os.path.join(OUT_DIR, f"T3_gain_over_bandpass_{snr_t}dB.csv"), index=False)
t3 = gains[gains.snr_in == CFG["SNR_TABLE"]]

# ---------------- Fixed-method analysis (no per-condition selection of the best wavelet)
# The real wavelet is chosen ONCE: highest mean SI-SNR over all noise types, modulations
# and SNRs in the BP + wavelet condition. The complex wavelet is fixed to CFG["FIXED_COMPLEX"].
bpw = df[df.condition == "BP + wavelet"]
FIXED_REAL = bpw[bpw.domain == "real"].groupby("label").SI_SNR.mean().idxmax().split(": ")[1]
frows = []
for (lab, mod, snr), sub in bpw.groupby(KEYS):
    b = bpi.loc[(lab, mod, snr)].sort_index()
    rec = dict(noise=lab, mod=mod, snr_in=snr)
    for tag, meth in [("real", FIXED_REAL), ("complex", CFG["FIXED_COMPLEX"])]:
        v = sub[sub.label == "BP + wavelet: " + meth].set_index("seg").sort_index()
        gsi = v.SI_SNR.values - b.SI_SNR.values
        ci = scipy.stats.t.ppf(0.975, len(gsi) - 1) * gsi.std(ddof=1) / np.sqrt(len(gsi))
        try: p = scipy.stats.wilcoxon(v.SI_SNR.values, b.SI_SNR.values).pvalue
        except ValueError: p = 1.0
        rec.update({f"{tag}_method": meth, f"{tag}_gain_dB": gsi.mean(), f"{tag}_CI95": ci,
                    f"{tag}_p": p, f"{tag}_BER_change": (v.BER.values - b.BER.values).mean(),
                    f"{tag}_SNR_gain_dB": (v.SNR.values - b.SNR.values).mean()})
    frows.append(rec)
fixed = pd.DataFrame(frows)
for tag in ["real", "complex"]:
    fixed[f"{tag}_p_holm"] = holm(fixed[f"{tag}_p"].values)
    fixed[f"{tag}_sig_pos"] = (fixed[f"{tag}_gain_dB"] > 0) & (fixed[f"{tag}_p_holm"] < 0.05)
    fixed[f"{tag}_sig_neg"] = (fixed[f"{tag}_gain_dB"] < 0) & (fixed[f"{tag}_p_holm"] < 0.05)
fixed.to_csv(os.path.join(OUT_DIR, "T5_fixed_method_gains.csv"), index=False)
print("\nFixed real wavelet (chosen once, globally):", FIXED_REAL)
print("\nGain over band-pass at", CFG["SNR_TABLE"], "dB (in-band):")
print(t3.round(4).to_string(index=False))

# %% --------------------------------------------------- Sensitivity analysis
def run_sens(mod, k, snr):
    s, bits, x, xb, s_bp, nref = make_trial(CFG["SENS_NOISE"], mod, snr, k)
    nb = bandpass(nref, mod); base = si_snr(s, xb)[1]; rows = []
    for rule in CFG["SENS_RULES"]:
        for sm in CFG["SENS_SIGMA"]:
            for fam, w, dom in METHODS:
                for L in (CFG["SENS_LEVELS"] if fam != "CWT" else [None]):
                    rows.append(dict(mod=mod, snr_in=snr, seg=k, rule=rule, sigma=sm, level=L or "-",
                                     method=f"{fam}-{w}", domain=dom,
                                     gain_dB=si_snr(s, denoise(xb, nb, fam, w, rule, sm, L))[1] - base))
    return rows
sens_out = Parallel(n_jobs=CFG["N_JOBS"])(delayed(run_sens)(m, k, snr) for snr in CFG["SENS_SNRS"]
                                           for m in MODS for k in range(CFG["N_SEG"]))
sens = pd.DataFrame([r for rows in sens_out for r in rows])
sens.to_csv(os.path.join(OUT_DIR, "sensitivity_raw.csv"), index=False)
t4 = (sens.groupby(["snr_in", "mod", "rule", "sigma", "level", "domain"]).gain_dB
          .agg(["mean", "std", "min", "max"]).reset_index())
best_t4 = (sens.groupby(["snr_in", "mod", "rule", "sigma", "level", "method"]).gain_dB.mean()
               .groupby(["snr_in", "mod", "rule", "sigma", "level"]).agg(["max", "idxmax"])
               .reset_index())
best_t4["best_method"] = best_t4["idxmax"].apply(lambda z: z[-1])
best_t4.drop(columns="idxmax").rename(columns={"max": "best_mean_gain_dB"}).to_csv(
    os.path.join(OUT_DIR, "T4_sensitivity.csv"), index=False)
t4.to_csv(os.path.join(OUT_DIR, "T4b_sensitivity_by_domain.csv"), index=False)
print("\nSensitivity — best mean SI-SNR gain over band-pass (dB):")
print(best_t4.drop(columns="idxmax").round(3).to_string(index=False))

# %% ------------------------------------------------------------- Figures
def curves(metric, ylab, fname, mods, lab=prim):
    fig, axs = plt.subplots(1, len(mods), figsize=(3.4 * len(mods), 3.3))
    axs = np.atleast_1d(axs)
    for ax, mod in zip(axs, mods):
        a = agg[(agg.noise == lab) & (agg["mod"] == mod)]
        tb = a[a.snr_in == CFG["SNR_TABLE"]]
        sel = [("Input", "Input (noisy)"), ("Band-pass only", "Band-pass only")]
        for cond, short in [("BP + wavelet", "BP +"), ("Wavelet only", "Wavelet only:")]:
            for dom in ["real", "complex"]:
                c = tb[(tb.condition == cond) & (tb.domain == dom)]
                lb = c.sort_values("SI_SNR_mean").label.iloc[-1]
                sel.append((lb, f"{short} best {dom}"))
        for i, (lb, nm) in enumerate(sel):
            d = a[a.label == lb].sort_values("snr_in")
            ax.errorbar(d.snr_in, d[f"{metric}_mean"], yerr=d[f"{metric}_std"], color=CB[i],
                        ls=LS[i], marker="osd^v<"[i], ms=4, lw=1.2, capsize=2, label=nm)
        if metric == "BER":
            ax.set_yscale("symlog", linthresh=1e-4); ax.set_ylim(bottom=0)
        ax.set_title(mod, fontsize=10)
        ax.set(xlabel="In-band input SNR (dB)" if CFG["SNR_DEF"] == "inband"
               else "Input SNR (dB)", ylabel=ylab); ax.grid(alpha=0.3)
    axs[-1].legend(fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False)
    fig.tight_layout(); save_fig(fig, fname)

curves("SI_SNR", "Output SI-SNR (dB)", "Fig_output_SISNR_vs_inband_SNR", MODS)
curves("SNR", "Output SNR (dB)", "Fig_output_SNR_vs_inband_SNR", MODS)
curves("BER", "Bit error rate", "Fig_BER_vs_inband_SNR", ["BPSK", "OFDM"])



for mod in MODS:                                  # time-domain example, segment 0
    s, bits, x, xb, s_bp, nref = make_trial(prim, mod, CFG["SNR_TABLE"], 0)
    row = t3[(t3.noise == prim) & (t3["mod"] == mod) & (t3.condition == "BP + wavelet")].iloc[0]
    fam, w = row.best_complex.split("-", 1)
    y = denoise(xb, bandpass(nref, mod), fam, w)
    fig, axs = plt.subplots(4, 1, figsize=(7, 7.5), sharex=True)
    for ax, (ttl, v), c in zip(axs, [("Clean", s), (f"Noisy ({prim}, in-band SNR "
                               f"{CFG['SNR_TABLE']} dB)", x), ("Band-pass only", xb),
                               (f"Band-pass + {row.best_complex}", y)], CB):
        ax.plot(t * 1e3, v, color=c, lw=0.6); ax.set_title(ttl, fontsize=9)
        ax.set_ylabel("Amplitude"); ax.grid(alpha=0.3)
    axs[-1].set_xlabel("Time (ms)"); fig.tight_layout(); save_fig(fig, f"Fig_time_domain_{mod}")

# ------------------------------------------- Crossover heatmaps (fixed methods)
labs = list(CFG["NOISE_SOURCES"]); snrs = CFG["SNR_LIST"]
for tag, meth in [("complex", CFG["FIXED_COMPLEX"]), ("real", FIXED_REAL)]:
    vals = {m: fixed[fixed["mod"] == m].pivot(index="noise", columns="snr_in",
                                               values=f"{tag}_gain_dB").loc[labs, snrs]
            for m in MODS}
    sig = {m: fixed[fixed["mod"] == m].pivot(index="noise", columns="snr_in",
                                              values=f"{tag}_p_holm").loc[labs, snrs] < 0.05
           for m in MODS}
    vmax = max(np.nanmax(np.abs(v.values)) for v in vals.values())
    fig, axs = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True)
    for ax, m in zip(axs, MODS):
        im = ax.imshow(vals[m].values, cmap="PuOr_r", vmin=-vmax, vmax=vmax, aspect="auto")
        for i in range(len(labs)):
            for j in range(len(snrs)):
                v = vals[m].values[i, j]
                ax.text(j, i, f"{v:.1f}" + ("*" if sig[m].values[i, j] else ""),
                        ha="center", va="center", fontsize=7,
                        color="white" if abs(v) > 0.6 * vmax else "black")
        ax.set_xticks(range(len(snrs))); ax.set_xticklabels(snrs)
        ax.set_yticks(range(len(labs))); ax.set_yticklabels(labs, fontsize=8)
        ax.set_xlabel("In-band input SNR (dB)"); ax.set_title(m, fontsize=10)
    cb = fig.colorbar(im, ax=axs, fraction=0.025, pad=0.02)
    cb.set_label(f"SI-SNR gain of BP + {meth} over BP only (dB)", fontsize=8)
    fig.text(0.5, -0.04, "* significant after Holm correction (p < 0.05)",
             ha="center", fontsize=8)
    save_fig(fig, f"Fig_crossover_heatmap_{tag}")

for snr_t in sorted({CFG["SNR_TABLE"], 0}):   # bar chart also at 0 dB
    tt = gains[gains.snr_in == snr_t]
    fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.6), sharey=True)
    for ax, mod in zip(axs, MODS):
        g = tt[(tt["mod"] == mod) & (tt.condition == "BP + wavelet")].set_index("noise").loc[labs]
        for j, (dom, c) in enumerate([("real", CB[0]), ("complex", CB[1])]):
            ax.bar(np.arange(len(labs)) + (j - 0.5) * 0.38, g[f"gain_{dom}_dB"], 0.38,
                   yerr=g[f"gain_{dom}_CI95"], color=c, capsize=2,
                   label=f"BP + best {dom} wavelet")
        ax.axhline(0, color="k", lw=0.8); ax.set_title(mod, fontsize=10)
        ax.set_xticks(range(len(labs))); ax.set_xticklabels(labs, rotation=35, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    axs[0].set_ylabel(f"SI-SNR gain over band-pass only (dB)\nin-band SNR {snr_t} dB")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, loc="lower center", ncol=2, frameon=False,
               bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.05, 1, 1)); save_fig(fig, f"Fig_gain_over_bandpass_{snr_t}dB")

# ------------------------------------------- Key numbers for the manuscript text
def rng_txt(x):
    return [round(float(np.min(x)), 2), round(float(np.max(x)), 2)]
key = {"N_SEG": CFG["N_SEG"], "fixed_real_wavelet": FIXED_REAL,
       "fixed_complex_wavelet": CFG["FIXED_COMPLEX"], "n_cells": int(len(fixed))}
for tag in ["real", "complex"]:
    f = fixed
    key[f"{tag}_sig_positive_cells"] = int(f[f"{tag}_sig_pos"].sum())
    key[f"{tag}_sig_negative_cells"] = int(f[f"{tag}_sig_neg"].sum())
    key[f"{tag}_gain_range_snr_le_-10"] = rng_txt(f[f.snr_in <= -10][f"{tag}_gain_dB"])
    for m in MODS:
        fm = f[(f["mod"] == m) & (f.snr_in >= 0)]
        i = fm[f"{tag}_gain_dB"].idxmax()
        key[f"{tag}_{m}_gain_range_snr_ge_0"] = rng_txt(fm[f"{tag}_gain_dB"])
        key[f"{tag}_{m}_max_gain"] = {"dB": round(float(fm.loc[i, f"{tag}_gain_dB"]), 2),
                                      "CI95": round(float(fm.loc[i, f"{tag}_CI95"]), 2),
                                      "noise": fm.loc[i, "noise"], "snr_in": int(fm.loc[i, "snr_in"])}
    key[f"{tag}_plainSNR_gain_range_snr_le_-10"] = rng_txt(f[f.snr_in <= -10][f"{tag}_SNR_gain_dB"])
    key[f"{tag}_BER_change_max_snr_le_-10"] = round(float(
        f[f.snr_in <= -10][f"{tag}_BER_change"].max()), 4)
# first in-band SNR at which the fixed complex wavelet is significantly positive
cross = {}
for (lab, m), sub in fixed.groupby(["noise", "mod"]):
    pos = sub[sub.complex_sig_pos].snr_in
    cross[f"{lab} | {m}"] = int(pos.min()) if len(pos) else None
key["complex_first_sig_positive_snr"] = cross
key["sensitivity_best_gain_by_snr_mod"] = {
    f"{int(r.snr_in)} dB | {r['mod']}": [round(float(r["max"]), 3), r["idxmax"][-1]]
    for _, r in best_t4.loc[best_t4.groupby(["snr_in", "mod"])["max"].idxmax()].iterrows()}
with open(os.path.join(OUT_DIR, "key_numbers.json"), "w") as fh:
    json.dump(key, fh, indent=2, default=str)
print("\nKEY NUMBERS:\n" + json.dumps(key, indent=2, default=str))

print("\nAll outputs saved in", OUT_DIR)
print("Reminder: Runtime > Disconnect and delete runtime after outputs are saved.")
