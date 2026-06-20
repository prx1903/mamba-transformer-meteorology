# Technical Report

## Mamba vs TransformerEncoder for Meteorological Time-Series Modeling

## 1. Objective

This project evaluates whether a selective state-space model can provide a useful alternative to attention-based sequence modeling for tabular meteorological time series.

The study separates predictive performance from architecture-level scaling:

- A real Open-Meteo experiment compares Mamba, TransformerEncoder, LSTM, GRU, and TCN under the same data protocol.
- A controlled synthetic experiment compares Mamba and TransformerEncoder across increasing sequence lengths.

The study does not assume that one architecture must win every metric. Its purpose is to identify the conditions under which each model family is effective.

## 2. Dataset

The real-data experiment uses hourly Open-Meteo observations for Istanbul from January through March 2023.

Input variables:

- Temperature
- Relative humidity
- Wind speed
- Surface pressure

Precipitation is retained for data-quality analysis. The regression target is the next observed temperature:

```text
target_temperature_next(t) = temperature(t + 1)
```

The prepared dataset contains 2,159 rows after removing the final row without a future target.

## 3. Experimental Protocol

### 3.1 Sequence construction

- Input window: 48 hourly observations
- Forecast horizon: 1 step
- Real-data locations: 1
- Regression output: next-step temperature
- Classification output: threshold-derived proxy risk label

The classification label is not a verified extreme-weather event annotation. It exists only to support a controlled classification comparison.

### 3.2 Leakage controls

The experiment uses chronological splitting:

| Split | Ratio |
| --- | ---: |
| Train | 70% |
| Calibration | 15% |
| Test | 15% |

Controls applied:

- Rows are ordered chronologically.
- Normalization statistics are fitted only on the training split.
- Proxy-label thresholds are computed only from training data.
- The classification decision threshold is selected using calibration predictions.
- The selected threshold is frozen before test evaluation.
- No random split is used for the real-data experiment.

### 3.3 Compared models

- LSTM
- GRU
- Temporal Convolutional Network
- TransformerEncoder
- Mamba selective state-space model

The Mamba and Transformer configurations are parameter-comparable in the controlled long-sequence benchmark. The broader five-model comparison reports parameter count as an efficiency variable rather than claiming exact capacity parity.

### 3.4 Repetition

The same-dataset comparison uses five seeds:

```text
42, 123, 2024, 2025, 777
```

Reported summary values are means across these runs.

## 4. Evaluation Metrics

Predictive metrics:

- RMSE
- MAE
- R²
- Accuracy
- Macro-F1
- Weighted-F1
- ROC AUC

Efficiency metrics:

- Forward-pass runtime
- Throughput
- Peak CUDA memory
- NVML-measured energy per forward pass
- Trainable parameter count

Energy measurements are hardware-specific and should not be generalized beyond the tested environment.

## 5. Real-Data Results

### 5.1 Summary

| Model | RMSE ↓ | Macro-F1 ↑ | AUC ↑ | Runtime ms ↓ | Memory MB ↓ | Energy J ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LSTM | **1.7849** | 0.6543 | 0.7913 | **3.4850** | 60.1060 | 0.152 |
| GRU | 1.9389 | 0.6260 | 0.7466 | 3.5218 | 55.3770 | 0.152 |
| TCN | 1.9830 | **0.7180** | **0.8782** | 4.2259 | **21.9775** | **0.144** |
| TransformerEncoder | 2.2465 | 0.5884 | 0.6827 | 5.1611 | 27.3755 | 0.198 |
| Mamba | 2.2770 | 0.6466 | 0.7812 | 6.7361 | 28.2002 | 0.250 |

### 5.2 Regression

LSTM achieves the lowest RMSE. Mamba does not improve next-step temperature regression over the recurrent, convolutional, or TransformerEncoder baselines in this experiment.

![RMSE comparison](figures/open_meteo_rmse.png)

### 5.3 Classification

TCN achieves the strongest Macro-F1 and AUC. Mamba improves both classification-oriented metrics over TransformerEncoder, but does not outperform TCN.

| Macro-F1 | AUC |
| --- | --- |
| ![Macro-F1 comparison](figures/open_meteo_macro_f1.png) | ![AUC comparison](figures/open_meteo_auc.png) |

### 5.4 Efficiency

TCN provides the strongest combined classification and efficiency trade-off on the Open-Meteo task. Mamba is slower and consumes more measured energy than TransformerEncoder in this short-sequence configuration.

![Open-Meteo runtime](figures/open_meteo_runtime.png)

## 6. Controlled Long-Sequence Benchmark

The synthetic benchmark isolates sequence-length scaling. It is not used as evidence of real-data forecasting quality.

At sequence length 1,024:

| Model | Runtime ms ↓ | Peak CUDA memory MB ↓ | Energy/forward J ↓ |
| --- | ---: | ---: | ---: |
| TransformerEncoder | 13.2353 | 157.8677 | 0.98 |
| Mamba | **4.4845** | **38.4038** | **0.31** |

The tested Mamba configuration becomes more efficient at long sequence lengths, consistent with its linear-time sequence-processing design.

| Runtime scaling | Memory scaling |
| --- | --- |
| ![Runtime scaling](figures/complexity_runtime_by_sequence.png) | ![Memory scaling](figures/complexity_memory_by_sequence.png) |

![Energy scaling](figures/energy_per_forward_by_sequence.png)

## 7. Validity Controls

Published Mamba result rows satisfy:

```text
uses_real_mamba=True
benchmark_valid_for_claims=True
status=ok
```

The repository also supports a CPU fallback for smoke testing. Any result labeled `MambaFallback` is invalid for Mamba performance claims and is rejected by the curated-result validation script.

## 8. Interpretation

The real-data task and the synthetic scaling task answer different questions:

- For short real meteorological sequences, conventional recurrent and convolutional baselines remain highly competitive.
- Mamba improves classification-oriented metrics over TransformerEncoder but does not improve the real-task regression or efficiency results.
- For long controlled sequences, Mamba reduces runtime, memory, and measured energy relative to TransformerEncoder.

The evidence supports conditional benefits rather than universal superiority.

## 9. Limitations

- The real-data experiment uses one location and one historical period.
- The classification labels are threshold-derived proxies.
- Baselines are literature-inspired implementations, not complete reproductions of external systems.
- Exact parameter parity is limited primarily to the Mamba–Transformer scaling benchmark.
- Energy results depend on the tested GPU and NVML measurement setup.
- The synthetic experiment cannot establish real-world forecasting performance.
- No deployment, operational safety, infrastructure, or universal architecture claim is made.

## 10. Reproducibility

Core commands:

```bash
python scripts/download_real_data.py
python scripts/prepare_real_data.py
python scripts/run_forecasting_comparison.py --seeds 42 123 2024 2025 777 --strict-mamba
python scripts/benchmark_complexity.py --strict-mamba
python scripts/benchmark_energy.py --strict-mamba
python scripts/validate_curated_results.py
python scripts/check_report_consistency.py
```

Raw benchmark tables are stored under `results/`. Generated checkpoints, logs, and temporary artifacts are excluded from version control.

