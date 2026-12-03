"""Reanalysis for the review response (no new simulations).
Inputs: summary_mean_std.csv, T5_fixed_method_gains.csv (Drive: results/stage2b_final).
Outputs: printed numbers + CSVs used for the manuscript and Supplementary Table S2."""
import sys, numpy as np, pandas as pd, scipy.signal as ss, pywt
from scipy.stats import norm
D = sys.argv[1]; OUT = sys.argv[2]
FS = 32_000
BANDS = {"AM": (1000, 9000), "BPSK": (3000, 7000), "OFDM": (3500, 6500)}

# ---------- m6: FIR specifications (effective zero-phase response |H|^2) ----------
print("== FIR (129-tap Hamming, filtfilt -> |H|^2)")
fir_rows = []
for m, (lo, hi) in BANDS.items():
    h = ss.firwin(129, (lo, hi), pass_zero=False, fs=FS)
    f, H = ss.freqz(h, worN=2**16, fs=FS); G = np.abs(H) ** 2          # effective
    GdB = 20 * np.log10(G + 1e-300)
    pb = (f >= lo + 500) & (f <= hi - 500)
    ripple = GdB[pb].max() - GdB[pb].min()
    # -6 dB (of |H|^2) edges and transition width to -40 dB
    lo6 = f[(f < (lo + hi) / 2) & (GdB > -6)][0]; hi6 = f[(f > (lo + hi) / 2) & (GdB > -6)][-1]
    lo40 = f[(f < lo) & (GdB > -40)][0]; hi40 = f[(f > hi) & (GdB > -40)][-1]
    sb = (f < lo - 1000) | (f > hi + 1000)
    att = -GdB[sb].max()
    enbw = np.trapezoid(G ** 2, f)            # noise-equivalent bandwidth of the filtfilt chain (power gain |H|^4)
    trans = ((lo6 - lo40) + (hi40 - hi6)) / 2
    print(f"{m}: ripple {ripple:.3f} dB, -6 dB band {lo6:.0f}-{hi6:.0f} Hz, transition(-6 to -40 dB) {trans:.0f} Hz, "
          f"stopband att (>1 kHz from edge) {att:.1f} dB, ENBW {enbw:.0f} Hz")
    fir_rows.append(dict(mod=m, ripple_dB=ripple, f6_lo=lo6, f6_hi=hi6, trans_Hz=trans, stop_att_dB=att, ENBW_Hz=enbw))
fir = pd.DataFrame(fir_rows).set_index("mod")

# ---------- M3: Eb/N0 and per-subcarrier SNR from in-band SNR (white in-band noise) ----------
Rb = 1000; df_sc = FS / 256; Nsc = 17
off_b = 10 * np.log10(fir.loc["BPSK", "ENBW_Hz"] / Rb)
off_o = 10 * np.log10(fir.loc["OFDM", "ENBW_Hz"] / (Nsc * df_sc))
print(f"\n== Eb/N0 (BPSK) = SNR_in + {off_b:.2f} dB ; per-subcarrier SNR (OFDM) ~ SNR_in + {off_o:.2f} dB")
for snr in (-10, -5, 0, 5):
    eb = snr + off_b
    print(f"  SNR_in {snr:+d} dB -> Eb/N0 {eb:.1f} dB, theoretical BPSK BER {norm.sf(np.sqrt(2*10**(eb/10))):.2e}")

# ---------- M3: absolute levels ----------
s = pd.read_csv(f"{D}/summary_mean_std.csv")
cond = s[s.condition.isin(["Input (no processing)", "BP only"]) | s.condition.str.startswith("Input") | s.condition.str.startswith("BP only")]
print("\nconditions present:", s.condition.unique())
