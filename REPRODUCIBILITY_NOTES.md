# Reproducibility and verification

The repository includes archived run-level result summaries from Tasks 10–13 and de-identified ratings from the human evaluation pilot. The command `python -m jamia_eeg.cli verify` recomputes and verifies 16 headline numerical results using these archived summaries. The reporting scripts regenerate the main tables and figures without requiring model retraining.

The analysis code has been adapted from the original research notebooks into a standalone Python package, with configurable paths, command-line interfaces, and portable file handling while preserving the intended experimental protocols and analysis logic.

For reproducing the original Task 10 workflow, the optional `--pilot-dir` argument supports reuse of the Task 07 YAC/seed0 pilot results. Some LOSO recovery runs in Task 14 used BF16 precision. Numerical results from fresh training may vary with hardware, software versions, random seeds, and computational precision.

The package has undergone syntax checks, numerical verification, and synthetic protocol testing. A complete 18-participant retraining has not been performed following the conversion to the standalone package.

Archived summaries support verification of the reported numerical results. Fresh training and evaluation require the original [ZuCo 2.0 data](https://osf.io/2urht/), frozen sentence encoder, and specified software dependencies. Exact reconstruction of the original trial-level predictions would require the corresponding archived embeddings and trained checkpoints or saved score matrices, which are not bundled in this repository.

The training and evaluation commands produce fresh run-level outputs. The reporting and verification commands use the archived cohort summaries by default. Aggregating newly generated runs into the corresponding summary CSV format is a separate step and is not automated by the supplied commands.

See the [README](README.md) for setup instructions, analysis commands, and the source mapping for the included workflows.
