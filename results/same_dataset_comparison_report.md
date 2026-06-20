# Mamba vs TransformerEncoder for Meteorological Time-Series Modeling: Performance and Efficiency Evaluation

## Same-Dataset Open-Meteo Predictive Comparison

This report answers the advisor requirement that results should be compared against literature-inspired methods on the same dataset. The primary comparison is Mamba vs TransformerEncoder. LSTM, GRU, and TCN are included as contextual baselines under the same Open-Meteo protocol.

This project is not a Mamba success story. It is a controlled empirical evaluation showing where Mamba helps and where it does not.

## Article Motivation

The work is motivated by the Bhosale review on AI-driven meteorology. The review emphasizes datasets, sequence models, forecasting, classification, standardized metrics, computational efficiency, energy constraints, and accuracy-complexity trade-offs.

## Dataset and Leakage Controls

- Dataset mode: real
- Dataset name: Open-Meteo
- Regression target: `target_temperature_next`
- Features: temperature, humidity, wind speed, pressure
- Input window: 48
- Prediction horizon: 1
- Split: chronological train/validation/test
- Normalization: fitted on train split only
- Classification labels: threshold-derived proxy labels from train-split thresholds only
- Decision threshold: selected on validation/calibration predictions only and frozen for test

The classification labels are proxy labels for benchmark comparison, not verified event annotations.

## Compared Models

- LSTM recurrent sequence baseline
- GRU lightweight recurrent sequence baseline
- TCN temporal convolutional baseline
- TransformerEncoder attention-based baseline
- Mamba state-space sequence model

## Required Open-Meteo Summary Table

| Model | RMSE | Macro-F1 | AUC | Runtime ms | Memory MB | Energy J |
|---|---:|---:|---:|---:|---:|---:|
| LSTM | 1.7849 | 0.6543 | 0.7913 | 3.4850 | 60.1060 | 0.152 |
| GRU | 1.9389 | 0.6260 | 0.7466 | 3.5218 | 55.3770 | 0.152 |
| TCN | 1.9830 | 0.7180 | 0.8782 | 4.2259 | 21.9775 | 0.144 |
| TransformerEncoder | 2.2465 | 0.5884 | 0.6827 | 5.1611 | 27.3755 | 0.198 |
| Mamba | 2.2770 | 0.6466 | 0.7812 | 6.7361 | 28.2002 | 0.250 |

## Regression Results

LSTM achieved the lowest regression error. Mamba did not achieve the best RMSE on this task.

## Classification Results

TCN achieved the strongest Macro-F1 and AUC. Mamba was validly evaluated but did not outperform TCN on the threshold-derived classification task.

## Efficiency Results on the Open-Meteo Task

TCN achieved the strongest classification and efficiency trade-off in this same-dataset experiment. Mamba was slower and consumed more measured energy per forward than the strongest same-dataset baselines under this task.

## Parameter Fairness Clarification

The Mamba and Transformer models were parameter-comparable in the long-sequence benchmark. However, the same-dataset comparison includes architecture families with different parameter counts. Therefore, parameter count is reported as an efficiency variable rather than fully controlled across all baselines.

Same-dataset parameter counts: TCN 91,903; GRU 153,703; LSTM 204,703; Mamba 243,953; TransformerEncoder 244,503.

## Synthetic Long-Sequence Efficiency Benchmark

The synthetic long-sequence benchmark is separate from this Open-Meteo predictive comparison. It is useful for architecture-level Mamba vs Transformer runtime, memory, and measured-energy behavior under controlled synthetic sequence lengths. It should not be interpreted as proof of real-data forecasting superiority.

## Validity and Fallback Audit

- Strict Mamba requested: True
- Mamba execution status: real `mamba_ssm`
- Final Mamba rows: `uses_real_mamba=True`, `benchmark_valid_for_claims=True`, `status=ok`
- If `MambaFallback` appears in any future run, that row is a smoke-test only and invalid for Mamba scientific claims.

## Confusion Matrices and Classification Reports

Per-model and per-seed outputs are stored under:

- `outputs/results/confusion_matrix_<model_name>_seed_<seed>.txt`
- `outputs/results/classification_report_<model_name>_seed_<seed>.txt`

## Safe Conclusion

In the Open-Meteo same-dataset experiment, Mamba improves over TransformerEncoder in classification-oriented metrics, but it does not improve regression error or efficiency. LSTM achieved the lowest regression error, while TCN achieved the strongest classification and efficiency trade-off. Therefore, the same-dataset results do not support universal Mamba superiority.

Separately, the synthetic long-sequence benchmark remains useful for analyzing architecture-level efficiency behavior, but it should not be interpreted as proof of real-data forecasting superiority.

## Limitations

- Mamba did not outperform all baselines on Open-Meteo.
- The classification labels are threshold-derived proxy labels, not verified extreme-weather event annotations.
- Open-Meteo target is next-step weather-variable prediction, not infrastructure forecasting.
- Parameter parity was mainly enforced for the Mamba-Transformer long-sequence benchmark, not all baseline models in this same-dataset comparison.
- Baselines are literature-inspired, not exact SOTA reproductions.
- Energy measurement is hardware-specific and depends on NVML availability.
- Results are dataset-specific and may not generalize to other meteorological datasets.
- The synthetic benchmark should not be interpreted as real-data forecasting evidence.
- No field-use readiness claim is made.
