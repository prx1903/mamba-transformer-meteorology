# Mamba vs TransformerEncoder for Meteorological Time-Series Modeling

An empirical PyTorch study comparing Mamba, TransformerEncoder, LSTM, GRU, and TCN for meteorological sequence modeling—measuring predictive quality, runtime, GPU memory, and energy consumption.

The project deliberately separates two questions:

1. Which architecture performs best on the same real Open-Meteo forecasting task?
2. How do Mamba and self-attention scale under controlled long-sequence workloads?

The results are reported with explicit claim boundaries. Mamba improves over TransformerEncoder on classification-oriented metrics in the tested real-data task, but does not improve regression error or efficiency there. LSTM achieves the lowest RMSE, while TCN provides the strongest classification and efficiency trade-off.

## Project Overview

The real-data experiment uses hourly Open-Meteo observations for Istanbul:

- Temperature
- Relative humidity
- Wind speed
- Surface pressure
- Precipitation

Models receive a 48-step historical window and predict the next observed temperature. A second output performs threshold-derived proxy classification. The classification target is a benchmark label—not a verified extreme-weather event annotation.

Five random seeds are evaluated with a chronological train/calibration/test protocol. Normalization and label thresholds are fitted using training data only; classification decision thresholds are selected on calibration data and frozen before test evaluation.

## Features

- Five-model same-dataset comparison: LSTM, GRU, TCN, TransformerEncoder, and Mamba
- Multi-task regression and classification evaluation
- Chronological splitting with leakage controls
- Train-only normalization and risk-label thresholds
- Calibration-only classification threshold selection
- Multi-seed aggregation
- Runtime, CUDA memory, throughput, and NVML energy measurement
- Parameter-parity audit for the Mamba–Transformer synthetic benchmark
- Strict distinction between real Mamba execution and CPU fallback smoke tests
- Automated report and benchmark consistency checks
- Reproducible Open-Meteo downloader and preprocessing pipeline

## Tech Stack

| Area | Technologies |
| --- | --- |
| Deep learning | PyTorch, Mamba SSM, causal-conv1d |
| Baselines | LSTM, GRU, TCN, TransformerEncoder |
| Data | Open-Meteo Historical Weather API, Pandas |
| Evaluation | scikit-learn, NumPy |
| Efficiency | CUDA events, PyTorch memory metrics, NVML |
| Visualization | Matplotlib |
| Quality | Pytest, consistency audits, GitHub Actions |

## System Architecture

```mermaid
flowchart LR
    API["Open-Meteo API"] --> Prepare["Download & Preprocess"]
    Prepare --> Split["Chronological Train / Calibration / Test"]
    Split --> Normalize["Train-only Normalization"]
    Normalize --> Windows["48-step Sequence Windows"]
    Windows --> Models["LSTM · GRU · TCN · Transformer · Mamba"]
    Models --> Regression["Next-step Temperature"]
    Models --> Classification["Proxy Risk Classification"]
    Regression --> Metrics["RMSE · MAE · R²"]
    Classification --> Metrics2["Macro-F1 · AUC"]
    Models --> Efficiency["Runtime · Memory · Energy"]
    Metrics --> Reports["Curated Results"]
    Metrics2 --> Reports
    Efficiency --> Reports
```

The complete methodology, leakage controls, benchmark protocol, and limitations are documented in [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md).

## Results

### Open-Meteo same-dataset comparison

Five-seed means:

| Model | RMSE ↓ | Macro-F1 ↑ | AUC ↑ | Runtime ms ↓ | Memory MB ↓ | Energy J ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LSTM | **1.7849** | 0.6543 | 0.7913 | **3.4850** | 60.1060 | 0.152 |
| GRU | 1.9389 | 0.6260 | 0.7466 | 3.5218 | 55.3770 | 0.152 |
| TCN | 1.9830 | **0.7180** | **0.8782** | 4.2259 | **21.9775** | **0.144** |
| TransformerEncoder | 2.2465 | 0.5884 | 0.6827 | 5.1611 | 27.3755 | 0.198 |
| Mamba | 2.2770 | 0.6466 | 0.7812 | 6.7361 | 28.2002 | 0.250 |

Key findings:

- LSTM produces the lowest next-step temperature RMSE.
- TCN produces the best Macro-F1 and AUC while using the least memory and energy.
- Mamba improves classification metrics over TransformerEncoder.
- Mamba does not improve real-task regression error, runtime, memory, or energy.
- These results do not support universal Mamba superiority.

| RMSE | Macro-F1 |
| --- | --- |
| ![Open-Meteo RMSE](figures/open_meteo_rmse.png) | ![Open-Meteo Macro-F1](figures/open_meteo_macro_f1.png) |

| AUC | Runtime |
| --- | --- |
| ![Open-Meteo AUC](figures/open_meteo_auc.png) | ![Open-Meteo runtime](figures/open_meteo_runtime.png) |

### Controlled long-sequence benchmark

The synthetic benchmark is intentionally separate from the real-data forecasting experiment. At sequence length 1024, the tested Mamba configuration used:

| Model | Runtime ms ↓ | Peak CUDA memory MB ↓ | Energy/forward J ↓ |
| --- | ---: | ---: | ---: |
| TransformerEncoder | 13.2353 | 157.8677 | 0.98 |
| Mamba | **4.4845** | **38.4038** | **0.31** |

This supports a bounded architecture-level observation: Mamba’s linear-time sequence mechanism becomes advantageous for sufficiently long sequences under the tested GPU configuration. It is not evidence of superior real-data forecasting.

| Runtime scaling | Memory scaling |
| --- | --- |
| ![Runtime by sequence length](figures/complexity_runtime_by_sequence.png) | ![Memory by sequence length](figures/complexity_memory_by_sequence.png) |

![Energy per forward pass](figures/energy_per_forward_by_sequence.png)

Raw curated tables are available in [results](results/). The consolidated analysis is in [TECHNICAL_REPORT.md](TECHNICAL_REPORT.md).

## Repository Structure

```text
mamba-transformer-meteorology/
├── config.py                  # Experiment and model configuration
├── dataset.py                 # Synthetic and real-data pipelines
├── model.py                   # Mamba sequence model
├── train.py                   # Training and evaluation pipeline
├── penalty.py                 # Differentiable synthetic-task penalty
├── scripts/                   # Download, preprocessing, training, and benchmarks
├── data/processed/            # Small reproducibility dataset
├── results/                   # Curated benchmark tables and audits
├── figures/                   # Personal-data-free result graphics
├── tests/                     # CPU-safe core tests
├── docs/                      # Methodology and data-source notes
└── colab/                     # GPU workflow
```

## Installation

### CPU development and smoke tests

```bash
git clone <repository-url>
cd mamba-transformer-meteorology
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
```

### Real Mamba GPU environment

Strict Mamba benchmark claims require a CUDA-compatible PyTorch environment with `mamba-ssm` and `causal-conv1d`:

```bash
pip install -r requirements-mamba.txt
python scripts/check_gpu.py
```

If `MambaFallback` appears, the run is a smoke test only and must not be used for scientific Mamba comparisons.

## Usage

### Regenerate the Open-Meteo dataset

The repository includes the small prepared dataset used by the published experiment. To regenerate it:

```bash
python scripts/download_real_data.py
python scripts/prepare_real_data.py
```

Open-Meteo attribution and usage notes are documented in [docs/data_sources.md](docs/data_sources.md).

### Fast CPU smoke test

```bash
python scripts/run_forecasting_comparison.py --smoke-test --force-cpu
```

This validates the pipeline but is not a valid real-Mamba benchmark.

### Full same-dataset comparison

```bash
python scripts/run_forecasting_comparison.py \
  --seeds 42 123 2024 2025 777 \
  --strict-mamba
```

### Complexity and energy benchmarks

```bash
python scripts/benchmark_complexity.py --strict-mamba
python scripts/benchmark_energy.py --strict-mamba
```

### Quality checks

```bash
python -m pytest
python scripts/validate_curated_results.py
python scripts/check_report_consistency.py
```

## Technical Report and Outputs

The repository includes:

- Open-Meteo RMSE, Macro-F1, AUC, and runtime charts
- Runtime and memory scaling across sequence lengths
- Energy-per-forward comparisons
- A technical report and real-data audit describing leakage controls
- Multi-seed raw result tables

The GitHub project is organized around source code, reproducible experiment scripts, technical documentation, result tables, and generated metric charts.

## Future Improvements

- Evaluate additional cities, seasons, and prediction horizons
- Use verified event labels instead of threshold-derived proxy classes
- Add probabilistic forecasts and uncertainty calibration
- Introduce exact hyperparameter-budget matching across every baseline
- Run repeated benchmarks across multiple GPU architectures
- Add bootstrap confidence intervals and statistical significance tests
- Compare against modern time-series architectures such as PatchTST and TimesNet
- Track experiments with MLflow or Weights & Biases
- Package reproducible GPU environments with containers

## Limitations

- The real-data experiment covers one location and one historical period.
- Classification labels are proxy labels, not verified weather events.
- Energy measurements depend on the tested hardware and NVML availability.
- Parameter parity is strongest for the Mamba–Transformer long-sequence benchmark, not across all five models.
- The synthetic benchmark cannot be used as real forecasting evidence.
- No deployment-readiness, safety, infrastructure, or universal-superiority claim is made.

## License

Code is released under the [MIT License](LICENSE). Open-Meteo data is subject to its own terms and attribution requirements.
