# Wavelet denoising vs band-pass filtering in real underwater ambient noise

Code accompanying the manuscript:

> [CONFIRM: authors]. "SNR-Dependent Benefit of Analytic Complex Wavelet Denoising over
> Band-Pass Filtering for AM, BPSK and OFDM Signals in Real Underwater Ambient Noise,"
> [CONFIRM: journal], [year].

The code benchmarks real-valued wavelets (DWT and SWT: sym8, db8, coif5, bior4.4, rbio6.8) and
analytic complex wavelets (CWT: Morse, Morlet, Bump) with SURE soft thresholding against
band-pass filtering alone. AM, BPSK and OFDM test signals are mixed with seven real ambient
noise records at in-band SNRs from −20 to 5 dB. Performance is measured with SNR, MSE, PSNR,
scale-invariant SNR (SI-SNR) and bit error rate (BER), over 100 noise segments per condition,
with Holm-corrected Wilcoxon tests.

## Repository structure

```
scripts/
  check_data_step1_inventory.py     # inventory of the data folder; noise DC/PSD check
  check_data_step2_noise_records.py # loads every noise record; statistics and PSD figure
  run_benchmark.py                  # main experiment: all tables, key_numbers.json, figures
  make_figures.py                   # Figs. 3-6 of the manuscript from T5_fixed_method_gains.csv
  make_flowchart.py                 # Fig. 1 (editable SVG, PNG, PDF)
data/      # place the noise recordings here (not included; see data/README.md)
results/   # outputs are written here (see results/README.md)
```

## Requirements

Python 3.13 (tested with 3.12 and 3.13). Install the pinned versions used in the study:

```
pip install -r requirements.txt
```

## How to run

**Google Colab (as used in the study).** Upload the noise files to
`/content/drive/MyDrive/Shiny/`, open each script as a notebook, and run it. The scripts mount
Google Drive automatically. Recommended runtime: **CPU, standard RAM** (no GPU benefit; signals
are 3200 samples long). The full benchmark with 100 segments took about 2 h on Colab CPU.
Results are checkpointed after every noise type and modulation, so an interrupted run can be
resumed by running the script again.

**Local machine.**

```
export SHINY_DIR=$PWD/data            # folder with the noise recordings
export OUT_DIR=$PWD/results/stage2b_final
python scripts/check_data_step2_noise_records.py
python scripts/run_benchmark.py
python scripts/make_figures.py results/stage2b_final/T5_fixed_method_gains.csv
python scripts/make_flowchart.py
```

All random choices (segment selection, data bits, AM phase) use the fixed seed 42.

## Outputs and their place in the manuscript

| Output file | Manuscript item |
|---|---|
| `T1_noise_characterisation.csv` | Table 2 (noise characteristics) |
| `figures/Fig_noise_PSD.png` (from `check_data_step2` / `run_benchmark`) | Fig. 2 (noise spectra) |
| `make_flowchart.py` | Fig. 1 (processing chain) |
| `make_figures.py` → `Fig3_wavelet_spectra` | Fig. 3 (analytic wavelet spectra) |
| `T5_fixed_method_gains.csv` → `Fig4`, `Fig5` | Figs. 4–5 (crossover maps), Tables 4–6 |
| `T5_fixed_method_gains.csv` → `Fig6` | Fig. 6 (plain SNR vs SI-SNR) |
| `T4_sensitivity.csv` | Table 7 (sensitivity analysis) |
| `T3_gain_over_bandpass_*dB.csv`, `gains_all_snr.csv` | Section 4.6; Supplementary Table S1 |
| `key_numbers.json` | All numbers quoted in the Abstract, Results and Conclusion |
| `identity_check.csv` | Section 3.8 (zero-threshold reconstruction check) |
| `config_and_versions.json` | All parameters and library versions |

## Parameters

All settings are in the `CFG` dictionary at the top of `run_benchmark.py` and are listed in
Table 3 of the manuscript. Key values: sampling rate 32 kHz; 0.1 s segments; carrier 5 kHz;
AM gating 1 kHz; BPSK 1 kbit/s; OFDM 256-point IFFT, 64-sample cyclic prefix, 17 QPSK
subcarriers in 4–6 kHz; 129-tap zero-phase FIR band-pass filters (AM 1–9 kHz, BPSK 3–7 kHz,
OFDM 3.5–6.5 kHz); J = 5 decomposition levels; CWT 0.5–15 kHz with 16 voices per octave.

## Data availability

The ambient noise recordings were provided by the National Institute of Ocean Technology
(NIOT), Chennai, India, and are not redistributed here. [CONFIRM: access conditions].
See `data/README.md` for the expected file names and sampling rates.

## Use of AI tools

The code was developed with assistance from Claude (Anthropic). All experiments were run and
all results were checked by the authors.

## Licence

MIT (see `LICENSE`). [CONFIRM: choice of licence]

## Citation

See `CITATION.cff`. [CONFIRM: update after publication]

## Supplementary Table S1 and data checks

```bash
python scripts/make_table_S1.py results/stage2b_final/gains_all_snr.csv results/supplementary
python scripts/check_data_step3_shipbio_spectrum.py "$SHINY_DIR/Ship_Bio.wav"
```

`make_table_S1.py` writes `Supplementary_Table_S1.docx` and `Table_S1_best_wavelet_per_combination.csv` (condition iii, 126 rows). `check_data_step3_shipbio_spectrum.py` reproduces the Ship/biological spectral figures quoted in Section 3.1. Both run on CPU.

## Review response: reanalysis scripts (no new simulations)

```bash
python scripts/review_bandwidths.py                     # Section 3.5.2: scale bandwidths near 5 kHz
python scripts/review_reanalysis_filters.py results/stage2b_final .   # Section 3.4 filter specs, Eb/N0 mapping
python scripts/make_table_S2.py results/stage2b_final/summary_mean_std.csv results/supplementary   # Table S2
python scripts/hodges_lehmann.py results/stage2b_final/raw_results.csv results/supplementary      # Table S3 (M4)
```

`make_table_S2.py` appends Table S2 to the document written by `make_table_S1.py`; run S1 first.
