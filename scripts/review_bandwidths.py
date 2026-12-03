"""-3 dB bandwidth of one CWT scale near 5 kHz (Bump, Morse, Morlet) and of the level-2 DWT/SWT detail band
(review comment M1; Section 3.5.2). Runtime: CPU, seconds.  Usage: python scripts/review_bandwidths.py"""
import numpy as np, pywt
FS = 32000
P = {"Morse": dict(gamma=3, beta=20), "Morlet": dict(w0=6.0), "Bump": dict(mu=5.0, sigma=0.6)}
PEAK = {"Morse": (20 / 3) ** (1 / 3), "Morlet": 6.0, "Bump": 5.0}
def psi(name, w):                                   # same definitions as run_benchmark.py
    p = P[name]; out = np.zeros_like(w); pos = w > 0
    if name == "Morse":
        g, b = p["gamma"], p["beta"]; out[pos] = 2 * (np.e * g / b) ** (b / g) * w[pos] ** b * np.exp(-w[pos] ** g)
    elif name == "Morlet":
        out[pos] = 2 * np.exp(-(w[pos] - p["w0"]) ** 2 / 2)
    else:
        u = (w - p["mu"]) / p["sigma"]; m = pos & (np.abs(u) < 1); out[m] = 2 * np.exp(1 - 1 / (1 - u[m] ** 2))
    return out
fr = 500 * 2 ** (np.arange(80) / 16); fc = fr[np.argmin(abs(fr - 5000))]
f = np.linspace(1, 16000, 400001); w = 2 * np.pi * f / FS
print(f"scale nearest 5 kHz: {fc:.0f} Hz; top scale {fr[-1]:.0f} Hz; voice spacing {fc*(2**(1/16)-1):.0f} Hz")
for n in P:
    a = PEAK[n] * FS / (2 * np.pi * fc); G = psi(n, a * w) ** 2; G /= G.max(); b = f[G >= 0.5]
    print(f"{n:6s}: -3 dB {b[0]:.0f}-{b[-1]:.0f} Hz, bandwidth {b[-1]-b[0]:.0f} Hz")
for wn in ["db8", "sym8", "coif5"]:
    wv = pywt.Wavelet(wn); h = np.array(wv.dec_lo); g = np.array(wv.dec_hi)
    om = np.linspace(0, np.pi, 2 ** 16)
    H = lambda x, c: np.abs(np.exp(-1j * np.outer(x, np.arange(len(c)))) @ c)
    R = (H(2 * om, g) * H(om, h)) ** 2; R /= R.max(); fq = om / np.pi * FS / 2; b = fq[R >= 0.5]
    print(f"{wn:6s} level-2 detail: -3 dB {b[0]:.0f}-{b[-1]:.0f} Hz, bandwidth {b[-1]-b[0]:.0f} Hz")
