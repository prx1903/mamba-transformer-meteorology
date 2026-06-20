# Experiment Plan

Project: **Mamba vs TransformerEncoder for Meteorological Time-Series Modeling: Performance and Efficiency Evaluation**

## Primary Comparison

The primary experiment compares Mamba and TransformerEncoder on the same prepared Open-Meteo meteorological dataset. LSTM, GRU, and TCN are retained as contextual baselines so the result can be interpreted against common sequence-model families.

## Real Weather Dataset

Default real-data mode uses Open-Meteo weather observations.

```bash
python scripts/prepare_real_data.py
python scripts/run_forecasting_comparison.py --seeds 42 123 2024 2025 777
```

The regression target is `target_temperature_next`, a next-step observed weather variable. This mode supports only weather-variable prediction and threshold-derived proxy classification.

## Leakage Controls

- Real rows are sorted by timestamp.
- Train/calibration/test splits are chronological.
- Normalization statistics are computed on the training split only.
- Classification thresholds are computed from training data.
- Decision threshold selection is performed on calibration predictions only and applied unchanged to test.

## Synthetic Benchmark

The synthetic long-sequence benchmark is separate from the Open-Meteo predictive comparison. It is used only for bounded architecture-level efficiency observations for Mamba vs TransformerEncoder under the tested configuration.

## Reporting Rules

Allowed:

- Mamba improves over TransformerEncoder in classification-oriented metrics.
- Mamba does not improve regression error or efficiency on the Open-Meteo task.
- LSTM achieved the best regression result.
- TCN achieved the strongest classification and efficiency trade-off.
- Synthetic benchmark findings are reported separately from real-data predictive results.

Forbidden:

- No broad architecture-superiority claims.
- No real-world deployment or safety claims.
- No voltage prediction claims.
- No real extreme-weather event detection claims.
- No claims based on fallback rows.
