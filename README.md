# Confound-aware EEG-to-sentence retrieval

Research code for *Confound-Aware Evaluation of EEG-to-Sentence Retrieval: Nonsemantic Controls and Cross-Participant Generalization* (JAMIA Open, manuscript JAMIO-2026-0471).

This repository implements the ZuCo2 **18-participant** analyses: EEGNet-BN retrieval with sentence-identity-disjoint within-participant splits; paired Welch spectral and channel-statistic Ridge baselines; length/duration candidate matching; leave-one-participant-out (LOSO) training and equal-bank comparison; and the separate five-participant pilot human-relevance analysis.

## Verify the reported numerical results

Python 3.10+ is recommended. In a fresh environment:

```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m jamia_eeg.cli verify --results reference_results
```

The verifier recomputes 16 headline numerical results from the archived run-level summaries and human-rating records, including participant-level aggregation and paired differences. Expected result: `PASS`. This verification uses the archived results and does not require model retraining.

To regenerate the four main tables and five figures from the same archived files:

```bash
python -m jamia_eeg.cli paper-tables-figures --results reference_results --out outputs/paper
```

The generated plots reproduce the reported data and relationships; graphical layout may differ from the manuscript.

## Dataset and experimental workflow

Obtain the [ZuCo 2.0 dataset](https://osf.io/2urht/) from its original archive under its own terms (see the [dataset publication](https://aclanthology.org/2020.lrec-1.18/)). Raw EEG recordings and trained EEG model checkpoints are not redistributed in this repository. Archived run-level result summaries and de-identified human relevance ratings are provided in `reference_results/`. The expected local structure is:

```text
data/ZuCo2/
    task1-NR-2.0/results*_NR*.mat
    task2-TSR-2.0/results*_TSR*.mat
```

The analysis expects MATLAB HDF5 files with `sentenceData/rawData` and `sentenceData/content` (or `sentences`) and 105-channel processed EEG arrays. Check that your release's raw MAT files have this structure before starting the compute-intensive steps.

Model training and evaluation workflow (requires the original data, frozen sentence encoder, CPU/GPU time, and saved outputs from prior stages):

```bash
# (1) Train 18 participants x 5 sentence-disjoint splits (90 models).
python -m jamia_eeg.cli train-within --zuco2 data/ZuCo2 --out outputs/within

# (2) Reuse the exact splits and frozen SBERT targets for Ridge comparisons.
python -m jamia_eeg.cli ridge --zuco2 data/ZuCo2 --within outputs/within --out outputs/ridge

# (3) Resample 10-candidate banks (200 draws/query; length and duration controls).
python -m jamia_eeg.cli matching --within outputs/within --out outputs/matching

# (4) Train LOSO models (17 source participants per held-out participant; CUDA required).
python -m jamia_eeg.cli train-loso --zuco2 data/ZuCo2 --within outputs/within --cache outputs/loso_cache --out outputs/loso_saved

# (5) Compare frozen LOSO scores to within-participant scores on identical queries/banks.
python -m jamia_eeg.cli matched-loso --within outputs/within --loso-root outputs/loso_saved --out outputs/matched_loso
```

Use `--subjects`, `--held-out`, `--seeds`, and `--max-new` where supported to run smaller subsets. Run `python -m jamia_eeg.cli <command> --help` for command-specific options. The original Task 07 YAC seed-0 pilot may be supplied via `--pilot-dir` (the directory containing its metrics and saved matrices) to preserve the original 90-run provenance. Without that directory, the code trains YAC seed 0 again and will not reproduce its archived floating-point outputs exactly.

The analysis code has been adapted from the original research notebooks into a standalone Python package. The archived summaries in `reference_results/` support verification of the reported numerical results. Fresh training may produce numerical differences depending on hardware, software versions, random seeds, and computational precision. A complete retraining of all 18 participants has not been performed following the conversion to the standalone package.

The training and evaluation commands above write new run-level outputs. The reporting and verification commands use the archived summaries by default; aggregation of newly generated runs into the corresponding cohort-summary CSV format is a separate step and is not automated by these commands. See [Reproducibility and verification](REPRODUCIBILITY_NOTES.md) for further details.

## Protocol particulars

- Input: 105 processed EEG channels at 500 Hz; segments truncated or zero-padded to 2,500 samples; channel-wise standardization on the complete *valid segment* before truncation.
- Sentence identity: Unicode NFKC and whitespace normalization; grouped 80/20 split, seeds `0,1,2,3,4`; candidate sentences deduplicated within test bank.
- EEGNet-BN: 336,736 trainable parameters, 30 epochs, training batch 16, AdamW (`lr=1e-3`, `weight_decay=1e-4`), cosine annealing to `1e-5`, masked temporal pooling, normalized 384-dimensional `all-MiniLM-L6-v2` targets. No early stopping.
- Baselines: Welch log-bandpower and raw/standardized channel statistics; train-only scaler and grouped three-fold Ridge hyperparameter selection.
- Matching: banks of ten candidates, 200 draws, word-count tolerance ±5 words and duration tolerance ±500 samples, same eligible queries for all conditions. Durations are capped at 2,500 EEG samples.
- LOSO: 17-participant pooled training, evaluated on the held-out participant. Sentence stimuli may recur across participants; this is a participant-held-out, **not jointly stimulus-held-out**, evaluation.
- Human ratings: separate historical five-participant pilot, 15 queries, three top-ranked candidate pairs per query, three raters. Ratings were not rerun on the revised 18-participant models.
- Independent statistical units for manuscript CIs: 18 participant-level means (seeds aggregated within each participant), not 90 independent model fits.

## Source mapping

| Module | Analysis notebooks |
|---|---|
| `within.py` | Task 07 YAC pilot; Task 10 full cohort sentence-disjoint EEGNet-BN |
| `ridge.py` | Task 09 YAC fairness pilot; Task 11 full cohort spectral Ridge |
| `matching.py` | Task 08 YAC matched controls; Task 12 full cohort matching |
| `loso_train.py` | Task 14 missing-fold recovery (original 17-participant LOSO setup) |
| `loso.py` | Task 13 equal-bank LOSO |
| `human.py` | HumanEval one-click pilot reanalysis |
| `report.py` / `figures.py` | Final tables and figure calculations |

The source mapping covers the training, evaluation, and reporting workflows included in this package. Earlier audit and reanalysis notebooks (Tasks 05 and 06) and other historical diagnostics are discussed separately in the manuscript and are not bundled here. Notebook-specific setup, troubleshooting cells, personal Drive paths, and original recovery archives are also omitted.

## Code and privacy

No private Google Drive credentials or raw EEG recordings are included. `reference_results/` contains archived run-level experiment summaries and de-identified numerical rating records. `.gitignore` excludes local datasets, model checkpoints, and run artifacts. Check the license and consent terms of any additional files before publishing them.

Do not infer clinical communication capability or generalization to unseen sentences from these analyses. The paper tests EEG retrieval under the stated conditions.
