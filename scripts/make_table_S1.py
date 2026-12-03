"""Build Supplementary Table S1 (best wavelet per combination) from gains_all_snr.csv.

Input : <results>/stage2b_final/gains_all_snr.csv  (written by scripts/run_benchmark.py)
Output: Supplementary_Table_S1.docx  (Times New Roman, 11 pt, three-line table, landscape)
        Table_S1_best_wavelet_per_combination.csv
Runtime: CPU only (Colab CPU runtime is sufficient).
Usage : python make_table_S1.py <path/to/gains_all_snr.csv> <out_dir>
Requires: pandas, python-docx
"""
import os
import sys

import pandas as pd
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

src, out_dir = sys.argv[1], sys.argv[2]
os.makedirs(out_dir, exist_ok=True)

TITLE = ("SNR-Dependent Benefit of High-Resolution Analytic CWT (Bump Wavelet) Denoising over Band-Pass "
         "Filtering for On–Off Gated AM, BPSK and OFDM Signals in Real Underwater Ambient Noise")
NOISE_ORDER = ["Wind 1", "Wind 2", "Rain 1", "Rain 2", "Vessel", "Ship/biological", "Shackle"]
MOD_ORDER = ["AM", "BPSK", "OFDM"]

# ---------------------------------------------------------------- data
g = pd.read_csv(src)
b = g[g.condition == "BP + wavelet"].copy()          # condition (iii) only
assert len(b) == 126, len(b)
b["noise"] = pd.Categorical(b.noise, NOISE_ORDER, ordered=True)
b["mod"] = pd.Categorical(b["mod"], MOD_ORDER, ordered=True)
b = b.sort_values(["noise", "mod", "snr_in"]).reset_index(drop=True)


def num(v, nd):
    """Format with a true minus sign and no negative zero."""
    s = f"{v:.{nd}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace("-", "\u2212")


def gain_str(m, ci):
    star = "*" if abs(m) > ci else ""                 # 95 % CI excludes zero
    return f"{num(m, 2)} ± {ci:.2f}{star}"


def ber_str(v, mod):
    return "—" if mod == "AM" or pd.isna(v) else num(v, 4)


def p_str(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


rows = []
for r in b.itertuples():
    rows.append([r.noise, r.mod, num(r.snr_in, 0),
                 r.best_real, gain_str(r.gain_real_dB, r.gain_real_CI95), ber_str(r.BER_change_real, r.mod),
                 r.best_complex, gain_str(r.gain_complex_dB, r.gain_complex_CI95), ber_str(r.BER_change_complex, r.mod),
                 num(r.complex_minus_real_dB, 2), p_str(r.p_holm)])

# machine-readable copy (full precision)
csv_cols = ["noise", "mod", "snr_in", "best_real", "gain_real_dB", "gain_real_CI95", "BER_change_real",
            "best_complex", "gain_complex_dB", "gain_complex_CI95", "BER_change_complex",
            "complex_minus_real_dB", "p_wilcoxon", "p_holm", "sig_pos_real", "sig_neg_real",
            "sig_pos_complex", "sig_neg_complex"]
b[csv_cols].to_csv(os.path.join(out_dir, "Table_S1_best_wavelet_per_combination.csv"), index=False)

# summary figures quoted in the notes and in Section 4.1 of the manuscript
summ = dict(
    n_bump=int((b.best_complex == "CWT-Bump").sum()),
    n_morse=int((b.best_complex == "CWT-Morse").sum()),
    n_morlet=int((b.best_complex == "CWT-Morlet").sum()),
    top_real=b.best_real.value_counts().idxmax(), n_top_real=int(b.best_real.value_counts().max()),
    n_real_cfg=int(b.best_real.nunique()),
    real_pos=int(b.sig_pos_real.sum()), real_neg=int(b.sig_neg_real.sum()),
    cx_pos=int(b.sig_pos_complex.sum()), cx_neg=int(b.sig_neg_complex.sum()),
    cx_better=int(((b.complex_minus_real_dB > 0) & (b.p_holm < 0.05)).sum()),
    cx_worse=int(((b.complex_minus_real_dB < 0) & (b.p_holm < 0.05)).sum()),
    max_real=b.gain_real_dB.max(), max_cx=b.gain_complex_dB.max())
print(summ)

# ---------------------------------------------------------------- document
doc = Document()
st = doc.styles["Normal"]
st.font.name = "Times New Roman"
st.font.size = Pt(12)
st.font.color.rgb = RGBColor(0, 0, 0)
st.element.rPr.rFonts.set(qn("w:eastAsia"), "Times New Roman")

sec = doc.sections[0]
sec.orientation = WD_ORIENT.LANDSCAPE
sec.page_width, sec.page_height = Cm(29.7), Cm(21.0)
for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
    setattr(sec, side, Cm(2.0))
sec.left_margin = sec.right_margin = Cm(2.4)


def para(text, size=12, bold=False, italic=False, align=None, space_after=6, keep=False):
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.font.size, run.bold, run.italic = Pt(size), bold, italic
    run.font.name = "Times New Roman"
    run.font.color.rgb = RGBColor(0, 0, 0)
    p.paragraph_format.space_after = Pt(space_after)
    if align:
        p.alignment = align
    if keep:
        p.paragraph_format.keep_with_next = True
    return p


para("Supplementary material", 14, bold=True, align=WD_ALIGN_PARAGRAPH.CENTER)
para(TITLE, 12, italic=True, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=12)

cap = doc.add_paragraph()
r1 = cap.add_run("Table S1. ")
r1.bold = True
cap.add_run("Gain in scale-invariant signal-to-noise ratio (SI-SNR) over band-pass filtering alone for the best "
            "real and the best complex wavelet in each of the 126 noise–modulation–SNR combinations under "
            "condition (iii), band-pass filtering followed by wavelet thresholding.")
for r in cap.runs:
    r.font.size = Pt(11)
    r.font.name = "Times New Roman"
cap.paragraph_format.keep_with_next = True
cap.paragraph_format.space_after = Pt(4)

# ---- table
hdr1 = ["Noise", "Mod.", "SNR (dB)", "Best real wavelet", "", "", "Best complex wavelet", "", "",
        "Complex − real (dB)", "p (Holm)"]
hdr2 = ["", "", "", "Method", "ΔSI-SNR (dB)", "ΔBER", "Method", "ΔSI-SNR (dB)", "ΔBER", "", ""]
widths = [2.5, 1.6, 2.0, 2.6, 3.0, 1.8, 2.6, 3.0, 1.8, 2.2, 1.7]   # cm, total 24.8 cm

t = doc.add_table(rows=2 + len(rows), cols=11)
t.alignment = WD_TABLE_ALIGNMENT.CENTER
t.autofit = False


def set_cell(c, text, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER):
    c.text = ""
    p = c.paragraphs[0]
    p.alignment = align
    p.paragraph_format.space_after = Pt(0)
    p.paragraph_format.space_before = Pt(0)
    run = p.add_run(text)
    run.font.size = Pt(11)
    run.font.name = "Times New Roman"
    run.font.color.rgb = RGBColor(0, 0, 0)
    run.bold = bold


def border(tag, val, sz=None):
    e = OxmlElement("w:" + tag)
    e.set(qn("w:val"), val)
    if sz:
        e.set(qn("w:sz"), str(sz))
        e.set(qn("w:space"), "0")
        e.set(qn("w:color"), "000000")
    return e


for i, (a, bb) in enumerate(zip(hdr1, hdr2)):
    set_cell(t.cell(0, i), a, bold=True)
    set_cell(t.cell(1, i), bb, bold=True)
for k, row in enumerate(rows):
    for i, v in enumerate(row):
        set_cell(t.cell(k + 2, i), v, align=WD_ALIGN_PARAGRAPH.LEFT if i in (0, 3, 6) else WD_ALIGN_PARAGRAPH.CENTER)

# merges: group headers across, single headers down
t.cell(0, 3).merge(t.cell(0, 5))
t.cell(0, 6).merge(t.cell(0, 8))
for i in (0, 1, 2, 9, 10):
    t.cell(0, i).merge(t.cell(1, i))
for i in (3, 6):
    c = t.cell(0, i)
    for p in c.paragraphs[1:]:
        p._p.getparent().remove(p._p)

for row in t.rows:
    for i, c in enumerate(row.cells):
        c.width = Cm(widths[i])
    trPr = row._tr.get_or_add_trPr()
    cs = OxmlElement("w:cantSplit")
    trPr.append(cs)
for hr in (0, 1):                                        # repeat header on each page
    h = OxmlElement("w:tblHeader")
    t.rows[hr]._tr.get_or_add_trPr().append(h)

# fixed layout with explicit grid so every renderer honours the column widths
lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); t._tbl.tblPr.append(lay)
tw = OxmlElement("w:tblW"); tw.set(qn("w:w"), str(int(sum(widths) / 2.54 * 1440))); tw.set(qn("w:type"), "dxa")
for old in t._tbl.tblPr.findall(qn("w:tblW")):
    t._tbl.tblPr.remove(old)
t._tbl.tblPr.insert(1, tw)
for gc, w in zip(t._tbl.tblGrid.findall(qn("w:gridCol")), widths):
    gc.set(qn("w:w"), str(int(w / 2.54 * 1440)))

# three-line style: top rule, rule under header, bottom rule; thin rule under the spanning headers
tblPr = t._tbl.tblPr
tb = OxmlElement("w:tblBorders")
for tag, val, sz in [("top", "single", 12), ("left", "nil", None), ("bottom", "single", 12),
                     ("right", "nil", None), ("insideH", "nil", None), ("insideV", "nil", None)]:
    tb.append(border(tag, val, sz))
tblPr.append(tb)


def cell_bottom(cell, sz):
    tcPr = cell._tc.get_or_add_tcPr()
    tcb = OxmlElement("w:tcBorders")
    tcb.append(border("bottom", "single", sz))
    last = None
    for ch in tcPr:
        if ch.tag.split("}")[1] in ("cnfStyle", "tcW", "gridSpan", "hMerge", "vMerge"):
            last = ch
    (last.addnext(tcb) if last is not None else tcPr.insert(0, tcb))


for c in t.rows[1].cells:
    cell_bottom(c, 8)
for i in (3, 6):
    cell_bottom(t.cell(0, i), 4)

# ---- notes below the table
notes = (
    "Notes. Values are means over 100 segments ± the half-width of the 95% confidence interval (t distribution). "
    "ΔSI-SNR is the SI-SNR of band-pass filtering plus wavelet thresholding minus that of band-pass filtering alone; "
    "an asterisk (*) marks a gain whose 95% confidence interval excludes zero. "
    "ΔBER is the mean change in bit error rate relative to band-pass filtering alone (positive values indicate more "
    "errors); AM carries no bits, so no BER is given. "
    "The best wavelet in each combination is the one with the highest mean SI-SNR on the same 100 segments used to "
    "measure its gain, so these gains are optimistic; the main text therefore reports two fixed methods, SWT-db8 and "
    "CWT-Bump. "
    "Complex − real is the mean paired difference in SI-SNR between the best complex and the best real wavelet; "
    "p (Holm) is the Wilcoxon signed-rank p-value for that difference, Holm-corrected over 252 tests "
    "(126 combinations under conditions (iii) and (iv)). "
    "Summary: CWT-Bump was the best complex wavelet in {n_bump} of 126 combinations (CWT-Morse {n_morse}, "
    "CWT-Morlet {n_morlet}); the best real wavelet varied over {n_real_cfg} configurations, most often {top_real} "
    "({n_top_real}). Gains with a confidence interval wholly above zero: real {real_pos}, complex {cx_pos}; wholly "
    "below zero: real {real_neg}, complex {cx_neg}. The best complex wavelet was significantly better than the best "
    "real wavelet (p (Holm) < 0.05) in {cx_better} combinations and significantly worse in {cx_worse}. "
    "Source file: gains_all_snr.csv. "
    "SNR is the in-band input SNR. Abbreviations: Mod., modulation; SWT, stationary wavelet transform; DWT, discrete "
    "wavelet transform; CWT, continuous wavelet transform; BER, bit error rate."
).format(**summ)
p = para(notes, 11, space_after=0)
p.paragraph_format.space_before = Pt(4)

out = os.path.join(out_dir, "Supplementary_Table_S1.docx")
doc.save(out)
print("saved", out)
