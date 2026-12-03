# Fig. 1 of the manuscript: editable SVG flowchart, plus 300+ dpi PNG and vector PDF.
# Requires: cairosvg, Pillow, and a Times New Roman or Liberation Serif font.
# Editable SVG flowchart for Fig. 1 (Times New Roman, explicit box sizes, no crossings)
F = "Times New Roman, Liberation Serif, serif"
W, H = 1130, 1040
out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
       '<defs><marker id="ah" markerWidth="12" markerHeight="10" refX="11" refY="5" orient="auto">'
       '<path d="M0,0 L12,5 L0,10 z" fill="#000"/></marker></defs>',
       f'<rect width="{W}" height="{H}" fill="#fff"/>']
import re
from PIL import ImageFont
FR = "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf"
FI = "/usr/share/fonts/truetype/liberation/LiberationSerif-Italic.ttf"
def segs(t):   # "*x*" marks italic segments
    return [(p, i % 2 == 1) for i, p in enumerate(t.split("*")) if p]
def box(x, y, w, h, lines, fs=24):
    out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="8" fill="#fff" stroke="#000" stroke-width="2"/>')
    lh = fs * 1.2; y0 = y + h / 2 - lh * (len(lines) - 1) / 2 + fs * 0.35
    for i, t in enumerate(lines):
        parts = segs(t)
        widths = [ImageFont.truetype(FI if it else FR, fs).getlength(p) for p, it in parts]
        assert sum(widths) < w - 24, f"text too wide: {t}"      # ≥12 px padding each side
        cx = x + (w - sum(widths)) / 2
        for (p, it), wd in zip(parts, widths):
            st = ' font-style="italic"' if it else ''
            out.append(f'<text x="{cx:.1f}" y="{y0 + i*lh:.1f}" font-family="{F}" font-size="{fs}"{st}>{p}</text>')
            cx += wd
def line(pts, dash=False):
    d = " ".join(f"{x},{y}" for x, y in pts)
    out.append(f'<polyline points="{d}" fill="none" stroke="#000" stroke-width="2" '
               + ('stroke-dasharray="8,6" ' if dash else '') + 'marker-end="url(#ah)"/>')
def label(x, y, t, anchor="start", fs=24):
    out.append(f'<text x="{x}" y="{y}" font-family="{F}" font-size="{fs}" text-anchor="{anchor}">{t}</text>')

MX0, MX1 = 340, 800; MC = (MX0 + MX1) / 2; MW = MX1 - MX0
box(70, 30, 390, 80, ["Test signal *s*[*n*]", "AM, BPSK or OFDM"])
box(660, 30, 440, 80, ["Real noise records (7 sources)", "DC removal, resampled to 32 kHz"])
box(660, 160, 440, 80, ["Random 0.1 s segments", "(test and noise-only reference)"])
box(MX0, 300, MW, 80, ["Mixing at in-band input SNR", "*x*[*n*] = *s*[*n*] + *g*·*v*[*n*]"])
box(MX0, 450, MW, 80, ["Band-pass FIR filter", "129 taps, zero-phase"])
box(MX0, 600, MW, 110, ["Wavelet thresholding (SURE, soft)", "DWT, SWT: 5 real wavelets", "CWT: 3 analytic wavelets"])
box(MX0, 780, MW, 80, ["Performance metrics", "SNR, MSE, PSNR, SI-SNR, BER"])
box(MX0, 930, MW, 80, ["Statistics over 100 segments", "Mean ± SD, 95% CI, Wilcoxon–Holm"])
# main path
line([(410, 110), (410, 300)])                 # signal → mixing
line([(880, 110), (880, 160)])                 # records → segments
line([(720, 240), (720, 300)])                 # test segment → mixing
line([(MC, 380), (MC, 450)]); line([(MC, 530), (MC, 600)])
line([(MC, 710), (MC, 780)]); line([(MC, 860), (MC, 930)])
label(MC + 15, 572, "(iii) BP + wavelet")
# bypass lanes (dashed)
line([(MX0, 325), (60, 325), (60, 840), (MX0, 840)], dash=True); label(80, 312, "(i) Input")
line([(MX0, 490), (250, 490), (250, 805), (MX0, 805)], dash=True); label(70, 650, "(ii) BP only")
line([(MX1, 340), (860, 340), (860, 630), (MX1, 630)], dash=True)
label(875, 480, "(iv) Wavelet"); label(875, 507, "only")
# noise-only reference → sigma estimation
line([(1060, 240), (1060, 680), (MX1, 680)]); label(1045, 668, "σ from reference", anchor="end")
out.append("</svg>")
import os
os.makedirs("figures", exist_ok=True)
open("figures/Fig1_flowchart.svg", "w").write("\n".join(out))
import cairosvg
cairosvg.svg2png(url="figures/Fig1_flowchart.svg", write_to="figures/Fig1_flowchart.png", output_width=3000)
cairosvg.svg2pdf(url="figures/Fig1_flowchart.svg", write_to="figures/Fig1_flowchart.pdf")
