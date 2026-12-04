# ROB599 Lab 1

ScanNet++: 20 training / 10 validation scenes; evaluation scene `a08dda47a8`.
RTX 4090 (24 GB), seed 42, one trial per setting.

## Setup and reproduction

```bash
conda env create -f environment.yml
conda activate rob498
python -m pip install -e .
# Prepare data first using the guide below, then run:
bash scripts/reproduce_report.sh
```

[Data preparation and full settings](docs/REPRODUCTION.md).
`configs/` records exact selections; `evidence/` contains saved results.
Raw datasets and checkpoints are excluded. Submit the report PDF separately.

## AI assistance

Codex/ChatGPT substantially assisted with B–E code, data preparation, debugging,
evaluation, plots, documentation and report formatting/explanations.
I ran the experiments and am responsible for the submitted code and results.
