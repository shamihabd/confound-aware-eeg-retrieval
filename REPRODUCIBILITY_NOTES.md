# Reproducibility and verification

The completed summary CSVs packaged here come from the archived Task 10, 11, 12, and 13 results and the separate earlier human-rating pilot. `python -m jamia_eeg.cli verify` independently recomputes the 16 headline metrics from those saved summaries. The verification does **not** rerun training.

This repository is intended to preserve the analysis logic. Differences from the Colab notebooks are limited to path configuration, command-line orchestration, removal of runtime-specific setup/diagnostics, and portable file handling. The missing `SentenceTransformer` import in the extracted Task 10 module has been restored. The unused Colab temporary-copy branch in Task 11 has been removed without changing feature equations or spectral parameters.

The original Task 10 research archive reuses the Task 07 YAC/seed0 pilot; use the optional `--pilot-dir` when reproducing its provenance. The Task 14 recovery used BF16 for some folds; strict bitwise reproducibility depends on available GPU and library versions. The original saved LOSO matrices are not bundled.

The code package has been syntax-checked and given small synthetic protocol tests; no complete 18-participant retraining was run in the packaging environment. Expect complete retraining and fresh model comparison to require substantial compute.

Reference summaries can verify reported numbers; independent reconstruction of each score also requires the original MAT inputs, SBERT target cache, trained model checkpoints or saved cosine matrices, and exact software setup.
