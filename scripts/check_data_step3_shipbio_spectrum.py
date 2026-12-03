"""Spectral check of the NIOT Ship/biological record (Ship_Bio.wav, 25 kHz, int16).
Reproduces the figures quoted in Section 3.1 (Table 2 paragraph) of the manuscript.
Runtime: Colab CPU (no GPU needed). Usage: python check_data_step3_shipbio_spectrum.py /content/drive/MyDrive/Shiny/Ship_Bio.wav
Library versions used for the quoted numbers: see results manifest; numpy/scipy as in requirements.txt."""
import sys
import numpy as np
from scipy.io import wavfile
from scipy.signal import welch, butter, sosfiltfilt

path = sys.argv[1]
fs, x = wavfile.read(path)
x = x.astype(float) / 32768.0                      # int16 -> full scale = 1
clip = np.abs(x) >= 0.999
print(f"fs = {fs} Hz, samples = {len(x)}, clipped = {clip.sum()} ({100*clip.mean():.2f} %)")
idx = np.where(clip)[0]
groups = np.split(idx, np.where(np.diff(idx) > fs)[0] + 1)
print("clip clusters (s):", [(round(g[0]/fs, 1), round(g[-1]/fs, 1)) for g in groups if len(g)])

x = x - x.mean()                                    # DC removal, as in the benchmark
f, P = welch(x, fs, nperseg=8192)
tot = P.sum()
share = lambda a, b: 100 * P[(f >= a) & (f <= b)].sum() / tot
print(f"in-band share: AM 1-9 kHz {share(1000, 9000):.5f} %, BPSK 3-7 kHz {share(3000, 7000):.5f} %, "
      f"OFDM 3.5-6.5 kHz {share(3500, 6500):.5f} %")
c = np.cumsum(P) / tot
print(f"99 % of power below {f[np.searchsorted(c, 0.99)]:.0f} Hz")
f2, P2 = welch(x, fs, nperseg=2**16)
print(f"spectral peak at {f2[np.argmax(P2)]:.1f} Hz")
db = 10 * np.log10(P / P.max())
for fq in [1000, 2000, 3000, 4000, 6000, 8000, 10000, 12000]:
    print(f"  {fq:>5} Hz: {db[np.argmin(abs(f - fq))]:6.1f} dB re peak")
sos = butter(6, [3500, 6500], "bandpass", fs=fs, output="sos")
y = sosfiltfilt(sos, x)
n = len(y) // fs * fs
rms = y[:n].reshape(-1, fs).std(1)
print(f"per-second in-band RMS (3.5-6.5 kHz): {rms.min()*1e3:.2f}-{rms.max()*1e3:.2f} x 1e-3 of full scale")
