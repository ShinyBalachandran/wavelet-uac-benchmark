# Wavelet denoising vs band-pass filtering in real underwater ambient noise

Python code for the manuscript

> *SNR-Dependent Benefit of High-Resolution Analytic CWT (Bump Wavelet) Denoising over Band-Pass
> Filtering for On–Off Gated AM, BPSK and OFDM Signals in Real Underwater Ambient Noise*,
> submitted to *Engineering Research Express*.

**Authors:** Shiny B, Vijayalakshmi P\*, M. Monisha and Rajendran V  
Department of Electronics and Communication Engineering, Vels Institute of Science, Technology, and Advanced Studies (VISTAS), Chennai, India  
\*Corresponding author: viji.se@vistas.ac.in

The code benchmarks real-valued wavelets (DWT and SWT: sym8, db8, coif5, bior4.4, rbio6.8) and
analytic complex wavelets (CWT: Morse, Morlet, Bump) with SURE soft thresholding against band-pass
filtering alone. On–off gated AM, BPSK and OFDM test signals are mixed with seven real ambient
noise records at in-band SNRs from −20 to 5 dB. Performance is measured with SNR, MSE, PSNR,
scale-invariant SNR (SI-SNR) and bit error rate (BER) over 100 noise segments per condition,
with Holm-corrected Wilcoxon signed-rank tests.

## Repository structure

```
scripts/
  run_benchmark.py                    # main experiment: all result tables, key_numbers.json, figures
  check_data_step1_inventory.py       # inventory of the data folder; DC and PSD checks
  check_data_step2_noise_records.py   # loads every noise record; statistics and PSD figure (Fig. 2)
  check_data_step3_shipbio_spectrum.py# Ship/biological spectrum figures quoted in Section 3.1
  make_figures.py                     # Figs. 3–6 from T5_fixed_method_gains.csv
  make_flowchart.py                   # Fig. 1 (editable SVG, PNG, PDF)
  make_table_S1.py                    # Supplementary Table S1 (best wavelet per combination)
  make_table_S2.py                    # Supplementary Table S2 (absolute SI-SNR and BER); run after S1
  hodges_lehmann.py                   # median and Hodges–Lehmann estimates of the fixed-method gains
  review_bandwidths.py                # CWT scale and DWT band bandwidths near 5 kHz (Section 3.5.2)
  review_reanalysis_filters.py        # band-pass filter specifications and Eb/N0 mapping (Section 3.4)
data/      # place the noise recordings here (not included; see data/README.md)
results/   # outputs are written here (see results/README.md)
```

## Requirements

The results were produced on a Google Colab CPU runtime with Python 3.13.18 and the package
versions in `requirements.txt`, as recorded at run time in `config_and_versions.json`.

```
pip install -r requirements.txt
```

## How to run

**Google Colab (as used in the study).** Copy the noise files to `/content/drive/MyDrive/Shiny/`,
open each script as a notebook and run it; the scripts mount Google Drive automatically.
Recommended runtime: **CPU, standard RAM** (a GPU gives no benefit; each segment is 3200 samples).
Results are checkpointed after every noise type and modulation, so an interrupted run resumes
when the script is run again.

**Local machine.**

```
export SHINY_DIR=$PWD/data                    # folder with the noise recordings
export OUT_DIR=$PWD/results/stage2b_final
python scripts/check_data_step2_noise_records.py
python scripts/run_benchmark.py
python scripts/make_figures.py results/stage2b_final/T5_fixed_method_gains.csv
python scripts/make_flowchart.py
python scripts/make_table_S1.py results/stage2b_final/gains_all_snr.csv results/supplementary
python scripts/make_table_S2.py results/stage2b_final/summary_mean_std.csv results/supplementary
python scripts/hodges_lehmann.py results/stage2b_final/raw_results.csv results/supplementary
python scripts/review_bandwidths.py
python scripts/review_reanalysis_filters.py results/stage2b_final .
python scripts/check_data_step3_shipbio_spectrum.py "$SHINY_DIR/Ship_Bio.wav"
```

All random choices (segment selection, data bits, AM phase) use the fixed seed 42.

## Outputs and their place in the manuscript

| Output | Manuscript item |
|---|---|
| `make_flowchart.py` | Fig. 1 (processing chain) |
| `figures/Fig_noise_PSD.png` | Fig. 2 (noise spectra) |
| `T1_noise_characterisation.csv` | Table 2 (noise characteristics) |
| `make_figures.py` → `Fig3_wavelet_spectra` | Fig. 3 (analytic wavelet spectra) |
| `T5_fixed_method_gains.csv` → `Fig4`, `Fig5` | Figs. 4–5 (gain maps), Tables 4–6 |
| `T5_fixed_method_gains.csv` → `Fig6` | Fig. 6 (plain SNR vs SI-SNR) |
| `T4_sensitivity.csv` | Table 7 (sensitivity analysis) |
| `T3_gain_over_bandpass_*dB.csv`, `gains_all_snr.csv` | Section 4.6; Supplementary Table S1 |
| `summary_mean_std.csv` → `make_table_S2.py` | Section 4.1, 4.5; Supplementary Table S2 |
| `key_numbers.json` | Numbers quoted in the Abstract, Results and Conclusion |
| `identity_check.csv` | Section 3.8 (zero-threshold reconstruction check) |
| `config_and_versions.json` | All parameters and recorded library versions |

## Parameters

All settings are in the `CFG` dictionary at the top of `run_benchmark.py` and in Table 3 of the
manuscript: sampling rate 32 kHz; 0.1 s segments; carrier 5 kHz; AM gating 1 kHz; BPSK 1 kbit/s
with rectangular pulses; OFDM 256-point IFFT, 64-sample cyclic prefix, 17 QPSK subcarriers in
4–6 kHz; 129-tap Hamming FIR band-pass filters applied forward and backward (AM 1–9 kHz, BPSK
3–7 kHz, OFDM 3.5–6.5 kHz); J = 5 decomposition levels; CWT with 80 scales from 0.5 to 15.3 kHz,
16 voices per octave.

## Data availability

The ambient noise recordings were provided by the National Institute of Ocean Technology (NIOT),
Chennai, India, on formal request. They are third-party data and are not redistributed here;
requests should be addressed to NIOT. See `data/README.md` for the expected file names and
sampling rates.

## Use of AI tools

The code was developed with assistance from Claude (Anthropic). All experiments were run and all
results were checked by the authors.

## Licence

MIT (see `LICENSE`).

## Citation

Please cite the article and, for the code, the Zenodo archive of this repository. Citation
metadata for the code are in `CITATION.cff` (GitHub: "Cite this repository").
