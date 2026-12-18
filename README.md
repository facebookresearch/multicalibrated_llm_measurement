# Multicalibration for Unbiased Model-Based Prevalence Estimation

Replication materials for the paper and its Supplementary Information (SI).

## Quick start

```bash
conda create -n mcpe python=3.12 -y && conda activate mcpe   # conda-forge ships the OpenMP runtime LightGBM needs
pip install -r requirements.txt
make data      # download the CAP corpora and the ACS files (~1.5 GB)
make all       # every analysis, figure and table, then the PDFs
```

`make QUICK=1 all` is a smoke test with a few bootstrap replicates (about 30 minutes).
The full run takes several hours on a 12-core laptop, mostly in the bootstraps.
Building the PDFs (`make paper`) needs [Pandoc](https://pandoc.org) and LaTeX.

On macOS without conda, LightGBM needs `brew install libomp`.

## What `make all` runs

All analyses start from the model outputs released in `cap_analysis/data/inference_output/`.
Re-running the models is optional (see [Model inference](#model-inference)).

| Result | Make target | Script(s) | Output |
|---|---|---|---|
| Figure 1; SI Figures S2–S3; Table S5 (simulation) | `simulation` | `simulation/run_simulation.py` | `paper/images/figure_sim_*.png`, `sim_calibration.json` |
| SI Table S2, Figure S1, Table S5 (ACS) | `acs` | `acs_analysis/run_acs.py`, `bootstrap_acs.py`, `ipw_trimmed.py` | `paper/images/acs_*.json`, `figure_acs_v5.png`, `ipw_trimmed.json` |
| SI Table S3, Figure S4, Table S5 (CAP) | `cap` | `cap_analysis/opus/run_cap_opus.py`, `bootstrap_cap_opus.py`, `ipw_trimmed.py` | `paper/images/cap_*.json`, `figure_cap_score_distribution.png`, `ipw_trimmed.json` |
| Figure 2 | `figures` | `paper/make_figure_combined.py` | `paper/images/figure_combined_v1.png` |
| SI Section S2, Table S1 (Llama 3.3 70B) | `llama` | `cap_analysis/llama/run_llama.py`, `label_variant.py` | `paper/images/llama_*.json` |
| SI Section S7, Table S4 (ReadMe) | `readme` | `cap_analysis/readme_baseline.py` | `results/readme_baseline.txt` |
| SI Section S9, Figure S5, Table S6 (calibration sample size) | `learning-curve`, `figures` | `cap_analysis/opus/learning_curve.py`, `acs_analysis/learning_curve.py`, `paper/make_figure_learning_curve.py` | `results/learning_curve_*.csv`, `paper/images/figure_learning_curve.png` |
| SI Section S10, Tables S7–S8 (temporal shift) | `temporal` | `cap_analysis/opus/temporal.py`, `acs_analysis/temporal.py` | `results/temporal_{cap,acs}/` |
| SI Section S11, Table S9 (fine-tuned classifier) | `xlmr` | `run_cap_opus.py`, `bootstrap_cap_opus.py` on the XLM-R outputs | `results/xlmr/` |
| All SI table numbers in one file | `tables` | `paper/make_si_tables.py` | `results/si_tables.md` |
| PDFs | `paper` | `paper/compile.sh` | `paper/paper.pdf`, `paper/si_appendix.pdf` |

Random seeds are fixed throughout. With the pinned versions in `requirements.txt`,
`make all` reproduces the reported numbers. Other package versions (MCGrad in particular)
can change the last reported digit.

## Data

- **CAP** (Comparative Agendas Project, comparativeagendas.net): `cap_analysis/prepare_data.py`
  downloads seven corpora and builds `cap_analysis/data/*_final.csv` and `full_sample.csv`
  (105,000 documents; used by the Llama and XLM-R analyses).
- **The evaluation sample** is `cap_analysis/data/opus_30k_sample.csv` (30,000 documents, 5,000
  per sub-population, with expert codes). It is included in the repository.
- **ACS** (American Community Survey PUMS, 2016–2018; 2019 and 2021–2023 for SI Section S10):
  [folktables](https://github.com/socialfoundations/folktables) downloads it into `data/acs/`.

## Released model outputs (`cap_analysis/data/inference_output/`)

| Folder | Model | Used for |
|---|---|---|
| `opus-4-6-api-{binary,pyn}/` | Claude Opus 4.6 (Anthropic Message Batches API) | main text, SI |
| `llama-70b/full_scores.csv` | Llama 3.3 70B Instruct, first-token P(Yes) | SI Section S2 |
| `xlmr-finetuned-{binary,pyn}/` | fine-tuned XLM-RoBERTa-base | SI Section S11 |

The Opus folders contain every request as submitted (`requests.jsonl.gz`), every raw
response (`raw_results.csv`), the parsed outputs (`merged.csv`) and the batch metadata.

## Model inference

These steps are optional and not part of `make all`. Install `requirements-inference.txt` first.

| Target | What it does | Needs |
|---|---|---|
| `make inference-opus` | submits both Opus 4.6 campaigns to the Message Batches API (see `cap_analysis/opus/inference/README.md`) | `ANTHROPIC_API_KEY`; about $50 per campaign |
| `make inference-llama` | scores `full_sample.csv` with Llama 3.3 70B (4-bit) | A100 80GB; access to the gated `meta-llama` weights |
| `make finetune` | fine-tunes XLM-RoBERTa-base and scores the evaluation sample | GPU or Apple MPS, about 15 minutes |

Opus uses API-default sampling and Llama scores come from GPU inference, so re-run outputs
will differ slightly from the released ones.

## Repository layout

```
simulation/            simulation (Figure 1)
acs_analysis/          ACS application, trimmed IPW, learning curve, temporal shift
cap_analysis/
  prepare_data.py      download and standardize the CAP corpora
  opus/                CAP analysis with Claude Opus 4.6 (+ inference/), trimmed IPW, learning curve, temporal shift
  llama/               Llama 3.3 70B analysis (+ inference/)
  finetuned/           XLM-R fine-tuning
  readme_baseline.py   ReadMe (Hopkins and King 2010) baseline
  data/                evaluation sample and released model outputs
common/                trimmed IPW shared by ACS and CAP
paper/                 manuscript and SI sources, figure and table scripts, images
results/               intermediate outputs of the SI analyses
```

## License

The materials in this repository are released under the Creative Commons
Attribution-NonCommercial 4.0 International license (CC BY-NC 4.0). See `LICENSE`.
