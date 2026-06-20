# Methodological Gap Response

Advisor requirement: results should be compared to methods available in the literature on the same dataset.

## Response

The project compares Mamba against TransformerEncoder on the same Open-Meteo meteorological time-series dataset, with LSTM, GRU, and TCN included as contextual literature-inspired baselines. These baselines are literature-inspired because the Bhosale review identifies recurrent models, temporal convolutional or CNN-style models, Transformer-based models, and broader deep learning families as major categories in AI-driven meteorology.

All models use the same preprocessing, chronological split, input window, target definition, training budget, and metric suite.

Reported metrics include MSE, MAE, RMSE, R2, accuracy, macro-F1, weighted-F1, AUC, confusion matrix, classification report, runtime, peak CUDA memory, energy, throughput, and parameter count.

The comparison is literature-inspired, not an exact reproduction of each paper reviewed by Bhosale.

## Current Empirical Answer

The Open-Meteo result supports only the measured same-dataset comparison. Mamba improves over TransformerEncoder in classification-oriented metrics, but it does not improve regression error or efficiency on the Open-Meteo task. LSTM achieved the lowest regression error, and TCN achieved the strongest classification and efficiency trade-off.

## Separate Benchmark Note

The synthetic long-sequence benchmark remains separate. It analyzes architecture-level Mamba vs Transformer efficiency and should not be mixed with the Open-Meteo predictive-performance conclusion.
