"""Append Supplementary Table S2 (absolute SI-SNR and BER of the unprocessed input and of band-pass filtering
alone) to the supplementary document written by make_table_S1.py.

Input : <results>/stage2b_final/summary_mean_std.csv  (written by scripts/run_benchmark.py)
        <out_dir>/Supplementary_Table_S1.docx           (written by make_table_S1.py)
Output: <out_dir>/Supplementary_Material.docx (S1 + S2), <out_dir>/Table_S2_absolute_levels.csv
Runtime: CPU only.
Usage : python make_table_S2.py <path/to/summary_mean_std.csv> <out_dir>
Requires: pandas, python-docx
"""
import os
import sys

import pandas as pd
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

src, out_dir = sys.argv[1], sys.argv[2]
NOISE_ORDER = ["Wind 1", "Wind 2", "Rain 1", "Rain 2", "Vessel", "Ship/biological", "Shackle"]
MOD_ORDER = ["AM", "BPSK", "OFDM"]

s = pd.read_csv(src)
key = ["noise", "mod", "snr_in"]
inp = s[s.condition == "Input"].set_index(key)
bp = s[s.condition == "Band-pass only"].set_index(key)
assert len(inp) == len(bp) == 126
t = pd.DataFrame({"SI_in_mean": inp.SI_SNR_mean, "SI_in_sd": inp.SI_SNR_std,
                  "SI_bp_mean": bp.SI_SNR_mean, "SI_bp_sd": bp.SI_SNR_std,
                  "BER_in": inp.BER_mean, "BER_bp": bp.BER_mean}).reset_index()
t["BP_gain_dB"] = t.SI_bp_mean - t.SI_in_mean
t["noise"] = pd.Categorical(t.noise, NOISE_ORDER, ordered=True)
t["mod"] = pd.Categorical(t["mod"], MOD_ORDER, ordered=True)
t = t.sort_values(key).reset_index(drop=True)
t.to_csv(os.path.join(out_dir, "Table_S2_absolute_levels.csv"), index=False)
print("BP gain median %.2f dB, range %.2f to %.2f dB" % (t.BP_gain_dB.median(), t.BP_gain_dB.min(), t.BP_gain_dB.max()))


def num(v, nd):
    s_ = f"{v:.{nd}f}"
    if float(s_) == 0:
        s_ = s_.lstrip("-")
    return s_.replace("-", "−")


def ber(v, mod):
    return "—" if mod == "AM" or pd.isna(v) else f"{v:.4f}"


doc = Document(os.path.join(out_dir, "Supplementary_Table_S1.docx"))
brk = doc.add_paragraph().add_run()
brk.add_break(WD_BREAK.PAGE)

cap = doc.add_paragraph()
r1 = cap.add_run("Table S2. ")
r1.bold = True
cap.add_run("Absolute scale-invariant signal-to-noise ratio (SI-SNR) and bit error rate (BER) of the unprocessed input "
            "(condition i) and of band-pass filtering alone (condition ii), and the SI-SNR gain of band-pass filtering "
            "over the input, for each noise–modulation–SNR combination.")
for r in cap.runs:
    r.font.size = Pt(11); r.font.name = "Times New Roman"; r.font.color.rgb = RGBColor(0, 0, 0)
cap.paragraph_format.keep_with_next = True
cap.paragraph_format.space_after = Pt(4)

hdr1 = ["Noise", "Mod.", "SNR (dB)", "SI-SNR (dB)", "", "BP gain (dB)", "BER", ""]
hdr2 = ["", "", "", "Input", "BP only", "", "Input", "BP only"]
widths = [2.9, 1.6, 2.1, 3.4, 3.4, 2.6, 2.2, 2.2]
tab = doc.add_table(rows=2 + len(t), cols=8)
tab.alignment = WD_TABLE_ALIGNMENT.CENTER
tab.autofit = False


def set_cell(c, text, bold=False, align=WD_ALIGN_PARAGRAPH.CENTER):
    c.text = ""
    p = c.paragraphs[0]; p.alignment = align
    p.paragraph_format.space_after = Pt(0); p.paragraph_format.space_before = Pt(0)
    run = p.add_run(text)
    run.font.size = Pt(11); run.font.name = "Times New Roman"; run.font.color.rgb = RGBColor(0, 0, 0)
    run.bold = bold


def border(tag, val, sz=None):
    e = OxmlElement("w:" + tag); e.set(qn("w:val"), val)
    if sz:
        e.set(qn("w:sz"), str(sz)); e.set(qn("w:space"), "0"); e.set(qn("w:color"), "000000")
    return e


for i, (a, b) in enumerate(zip(hdr1, hdr2)):
    set_cell(tab.cell(0, i), a, bold=True); set_cell(tab.cell(1, i), b, bold=True)
for k, r in enumerate(t.itertuples()):
    vals = [str(r.noise), str(r.mod), num(r.snr_in, 0),
            f"{num(r.SI_in_mean, 2)} ± {r.SI_in_sd:.2f}", f"{num(r.SI_bp_mean, 2)} ± {r.SI_bp_sd:.2f}",
            num(r.BP_gain_dB, 2), ber(r.BER_in, r.mod), ber(r.BER_bp, r.mod)]
    for i, v in enumerate(vals):
        set_cell(tab.cell(k + 2, i), v, align=WD_ALIGN_PARAGRAPH.LEFT if i == 0 else WD_ALIGN_PARAGRAPH.CENTER)

tab.cell(0, 3).merge(tab.cell(0, 4)); tab.cell(0, 6).merge(tab.cell(0, 7))
for i in (0, 1, 2, 5):
    tab.cell(0, i).merge(tab.cell(1, i))
for i in (3, 6):
    for p in tab.cell(0, i).paragraphs[1:]:
        p._p.getparent().remove(p._p)

tblPr = tab._tbl.tblPr
lay = OxmlElement("w:tblLayout"); lay.set(qn("w:type"), "fixed"); tblPr.append(lay)
for old in tblPr.findall(qn("w:tblW")):
    tblPr.remove(old)
tw = OxmlElement("w:tblW"); tw.set(qn("w:w"), str(int(sum(widths) / 2.54 * 1440))); tw.set(qn("w:type"), "dxa")
tblPr.insert(1, tw)
for gc, w in zip(tab._tbl.tblGrid.findall(qn("w:gridCol")), widths):
    gc.set(qn("w:w"), str(int(w / 2.54 * 1440)))
for row in tab.rows:
    for i, c in enumerate(row.cells):
        c.width = Cm(widths[i])
    row._tr.get_or_add_trPr().append(OxmlElement("w:cantSplit"))
for hr in (0, 1):
    tab.rows[hr]._tr.get_or_add_trPr().append(OxmlElement("w:tblHeader"))
tb = OxmlElement("w:tblBorders")
for tag, val, sz in [("top", "single", 12), ("left", "nil", None), ("bottom", "single", 12),
                     ("right", "nil", None), ("insideH", "nil", None), ("insideV", "nil", None)]:
    tb.append(border(tag, val, sz))
tblPr.append(tb)


def cell_bottom(cell, sz):
    tcPr = cell._tc.get_or_add_tcPr()
    tcb = OxmlElement("w:tcBorders"); tcb.append(border("bottom", "single", sz))
    last = None
    for ch in tcPr:
        if ch.tag.split("}")[1] in ("cnfStyle", "tcW", "gridSpan", "hMerge", "vMerge"):
            last = ch
    (last.addnext(tcb) if last is not None else tcPr.insert(0, tcb))


for c in tab.rows[1].cells:
    cell_bottom(c, 8)
for i in (3, 6):
    cell_bottom(tab.cell(0, i), 4)

note = doc.add_paragraph()
nr = note.add_run(
    "Notes. SI-SNR values are means ± standard deviations over 100 segments. BP gain is the mean SI-SNR of band-pass "
    "filtering minus that of the unprocessed input. BER values are means over 10,000 BPSK bits or 34,000 OFDM bits; "
    "AM carries no bits. SNR is the in-band input SNR; because it is set in band, the unprocessed input contains all "
    "out-of-band noise of the record. For BPSK, Eb/N0 ≈ SNR + 5.6 dB, and for OFDM the per-subcarrier SNR ≈ SNR + "
    "1.0 dB, assuming in-band noise close to white. Source file: summary_mean_std.csv. Abbreviations: Mod., "
    "modulation; BP, band-pass.")
nr.font.size = Pt(11); nr.font.name = "Times New Roman"; nr.font.color.rgb = RGBColor(0, 0, 0)
note.paragraph_format.space_before = Pt(4)

out = os.path.join(out_dir, "Supplementary_Material.docx")
doc.save(out)
print("saved", out)
