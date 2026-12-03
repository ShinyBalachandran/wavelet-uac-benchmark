"""Median and Hodges-Lehmann (HL) estimate, with 95% CI, of the paired SI-SNR gain of each fixed method over
band-pass filtering alone (review comment M4). Input: raw_results.csv (per-segment rows from run_benchmark.py).
Output: <out_dir>/T_S3_median_HL.csv.   Runtime: CPU, about one minute.
Usage : python scripts/hodges_lehmann.py <results/stage2b_final/raw_results.csv> <out_dir>"""
import sys, os, numpy as np, pandas as pd
from scipy.stats import norm
raw, out = sys.argv[1], sys.argv[2]
use = ["noise", "mod", "snr_in", "seg", "condition", "family", "wavelet", "SI_SNR"]
df = pd.read_csv(raw, usecols=use)
key = ["noise", "mod", "snr_in", "seg"]
bp = df[df.condition == "Band-pass only"].set_index(key).SI_SNR

def hl_ci(d, alpha=0.05):
    d = np.asarray(d); n = d.size
    i, j = np.triu_indices(n)
    w = np.sort((d[i] + d[j]) / 2)                       # Walsh averages
    k = int(np.floor(n * (n + 1) / 4 - norm.ppf(1 - alpha / 2) * np.sqrt(n * (n + 1) * (2 * n + 1) / 24)))
    return np.median(w), w[max(k, 0)], w[min(w.size - 1 - k, w.size - 1)]

rows = []
for fam, wav, lab in [("SWT", "db8", "SWT-db8"), ("CWT", "Bump", "CWT-Bump")]:
    m = df[(df.condition == "BP + wavelet") & (df.family == fam) & (df.wavelet == wav)].set_index(key).SI_SNR
    g = (m - bp.loc[m.index]).reset_index(name="gain")
    for (nz, md, sn), grp in g.groupby(["noise", "mod", "snr_in"]):
        hl, lo, hi = hl_ci(grp.gain.values)
        rows.append(dict(method=lab, noise=nz, mod=md, snr_in=sn, n=len(grp), mean=grp.gain.mean(),
                         median=grp.gain.median(), HL=hl, HL_CI_lo=lo, HL_CI_hi=hi))
res = pd.DataFrame(rows)
os.makedirs(out, exist_ok=True); res.to_csv(os.path.join(out, "T_S3_median_HL.csv"), index=False)
for lab, r in res.groupby("method"):
    print(lab, "| HL CI wholly > 0:", int((r.HL_CI_lo > 0).sum()), "| wholly < 0:", int((r.HL_CI_hi < 0).sum()),
          "| HL >= 0.5 dB with CI > 0:", int(((r.HL >= 0.5) & (r.HL_CI_lo > 0)).sum()))
