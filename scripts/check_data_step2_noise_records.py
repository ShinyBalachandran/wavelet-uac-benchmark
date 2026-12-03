# =============================================================================
# Stage 1b add-on — inventory and diagnose ALL noise records in the Shiny folder
# Run after shiny_verify_stage1.py (same Colab session). Runtime: CPU, standard RAM.
# Steps: 1) unzip the hand-over archive  2) read sampling rates from the .docx
#        3) load every .mat / .wav / .txt record  4) statistics + PSD per record
#        5) one combined PSD figure (candidate replacement for the copied Wenz figure)
# =============================================================================
# %%
import os, re, glob, zipfile
import numpy as np, pandas as pd, scipy.io, scipy.signal
import matplotlib.pyplot as plt

import sys
BASE_DIR  = os.environ.get("SHINY_DIR", "/content/drive/MyDrive/Shiny")
OUT_DIR   = os.path.join(BASE_DIR, "results", "verification")
FIG_DIR   = os.path.join(OUT_DIR, "figures")
UNZIP_DIR = os.path.join(BASE_DIR, "unzipped")
os.makedirs(FIG_DIR, exist_ok=True)
plt.rcParams.update({"font.family": "serif",
                     "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 10})
CB = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#000000", "#999999"]

# Sampling rates (Hz) for files that do not store their own rate.
# Fill from the docx text printed in step 2.                          [CONFIRM]
FS_MAP = {
    "wind_data_1.mat": 25000,          # from the data provider's sampling-rate sheet
    "wind_data_2.mat": 25000,
    "winddata3.mat": 25000,
    "Ambient_shackle_Noise.mat": 50000,
    "Pinger noise data.txt": 32000,
}

# ---------------------------------------------------------------- 1) unzip
for z in glob.glob(os.path.join(BASE_DIR, "*.zip")):
    with zipfile.ZipFile(z) as zf:
        names = zf.namelist()
        print(f"\nArchive: {os.path.basename(z)} — {len(names)} entries")
        for n in names[:60]:
            print("   ", n)
        zf.extractall(UNZIP_DIR)
print("Extracted to:", UNZIP_DIR)

# ------------------------------------------------- 2) read .docx text (no extra library)
def docx_text(path):
    with zipfile.ZipFile(path) as z:
        xml = z.read("word/document.xml").decode("utf8", "ignore")
    return re.sub(r"<[^>]+>", "", re.sub(r"</w:p>", "\n", xml)).strip()

for d in glob.glob(os.path.join(BASE_DIR, "**", "*.docx"), recursive=True):
    txt = docx_text(d)
    print(f"\n--- {os.path.relpath(d, BASE_DIR)} ---\n{txt[:3000]}")
    print("Rates mentioned:", re.findall(r"\d+(?:\.\d+)?\s*[kK]?[Hh][Zz]", txt))

# ------------------------------------------------------- 3) loaders
def load_mat(path):
    try:
        d = scipy.io.loadmat(path, squeeze_me=True)
        return {k: v for k, v in d.items() if not k.startswith("__")}
    except NotImplementedError:                     # MATLAB v7.3 (HDF5)
        import h5py
        out = {}
        with h5py.File(path, "r") as f:
            f.visititems(lambda n, o: out.__setitem__(n, np.array(o).T)
                         if isinstance(o, h5py.Dataset) else None)
        return out

def load_record(path):
    """Return (signal, fs or None, note)."""
    name, ext = os.path.basename(path), os.path.splitext(path)[1].lower()
    if ext in (".wav", ".flac"):
        import soundfile as sf
        x, fs = sf.read(path, always_2d=True)
        return x[:, 0].astype(float), float(fs), f"{x.shape[1]} channel(s); ch 1 used"
    if ext == ".mat":
        d = load_mat(path)
        print(f"   variables in {name}: " +
              ", ".join(f"{k}{np.shape(v)}" for k, v in d.items()))
        fs = next((float(np.squeeze(d[k])) for k in d
                   if k.lower() in ("fs", "fsamp", "samplingrate", "sampling_frequency")), None)
        cands = {k: np.asarray(v) for k, v in d.items()
                 if isinstance(v, np.ndarray) and np.issubdtype(v.dtype, np.number) and v.size > 1000}
        if not cands:
            return None, fs, "no numeric array > 1000 samples"
        k = max(cands, key=lambda k: cands[k].size)
        x = cands[k]
        x = x[:, 0] if x.ndim > 1 and min(x.shape) > 1 else x.ravel()
        return x.astype(float), fs, f"variable '{k}' used"
    if ext == ".txt":
        df = pd.read_csv(path, sep=None, engine="python", header=None,
                         comment="%").apply(pd.to_numeric, errors="coerce").dropna()
        print(f"   {name}: {df.shape[0]} rows × {df.shape[1]} cols\n{df.head(3)}")
        if df.shape[1] >= 2 and np.all(np.diff(df.iloc[:, 0].values) > 0):
            t = df.iloc[:, 0].values
            return df.iloc[:, 1].values.astype(float), 1 / np.median(np.diff(t)), \
                   "col 1 = time, col 2 = signal (rate from time column)"
        return df.iloc[:, 0].values.astype(float), None, "col 1 used as signal"
    return None, None, "skipped"

# ------------------------------------------------ 4) diagnose every record
files = [p for p in glob.glob(os.path.join(BASE_DIR, "**", "*"), recursive=True)
         if p.lower().endswith((".mat", ".wav", ".flac", ".txt"))
         and "results" not in os.path.relpath(p, BASE_DIR).split(os.sep)]
rows, psds = [], {}
for p in sorted(files):
    name = os.path.basename(p)
    print(f"\n>> {os.path.relpath(p, BASE_DIR)}")
    try:
        x, fs, note = load_record(p)
    except Exception as e:
        print("   could not load:", e); continue
    if x is None or len(x) < 100:
        print("  ", note if x is None else "fewer than 100 numeric samples — skipped"); continue
    fs = fs or FS_MAP.get(name)
    m, ms = float(np.mean(x)), float(np.mean(x**2))
    rows.append({"file": os.path.relpath(p, BASE_DIR), "note": note, "fs_Hz": fs,
                 "samples": x.size, "duration_s": x.size / fs if fs else None,
                 "mean_DC": m, "std": float(np.std(x)), "mean_square": ms,
                 "DC_share_of_power_%": 100 * m**2 / ms if ms else None,
                 "peak_abs": float(np.max(np.abs(x)))})
    if fs:
        f, P = scipy.signal.welch(x - m, fs=fs, nperseg=min(8192, x.size))
        psds[name] = (f, P)
    else:
        print("   no sampling rate → set FS_MAP for this file to get its PSD")

stats = pd.DataFrame(rows)
stats.to_csv(os.path.join(OUT_DIR, "B3_all_noise_records.csv"), index=False)
pd.set_option("display.width", 200)
print("\n", stats.drop(columns="note").to_string(index=False))

# ------------------------------------------------ 5) combined PSD figure
if psds:
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (n, (f, P)) in enumerate(psds.items()):
        ax.semilogx(f[1:], 10 * np.log10(P[1:] + 1e-30), color=CB[i % len(CB)],
                    lw=1, label=os.path.splitext(n)[0])
    ax.set(xlabel="Frequency (Hz)", ylabel="PSD (dB re 1 unit²/Hz, uncalibrated)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(FIG_DIR, f"B_all_noise_psd.{ext}"), dpi=300, bbox_inches="tight")
    plt.show()
print("Saved: B3_all_noise_records.csv and figures/B_all_noise_psd.png/.pdf in", OUT_DIR)
