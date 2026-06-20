# Mamba vs TransformerEncoder for Meteorological Time-Series Modeling: Performance and Efficiency Evaluation

## Source Article

This project is motivated by Yogesh H. Bhosale's review article, `AI-Driven Meteorology for Weather Detection, Classification, Nowcasting and Forecasting (1991-2025): A Comprehensive Review of Deep Learning and Machine Learning Approaches`.

## Review Taxonomy Used

The review organizes AI-driven meteorology around datasets and inputs, model families, forecasting and classification tasks, application settings, and challenges such as standardized benchmarks, data imbalance, computational efficiency, energy constraints, and model complexity trade-offs.

## How This Project Fits

- Dataset/input: Open-Meteo tabular meteorological variables
- Task: next-step temperature prediction plus threshold-derived proxy classification
- Models: Mamba and TransformerEncoder as the primary comparison, with LSTM, GRU, and TCN as contextual baselines
- Metrics: regression, classification, and efficiency metrics
- Challenge addressed: fair same-dataset evaluation and performance-efficiency trade-off analysis

## What This Project Does Not Claim

- It is not a full AI-driven meteorology system.
- It does not validate field-use weather service behavior.
- It does not evaluate infrastructure prediction.
- It does not use verified extreme-weather event annotations.
- It does not prove a universal architecture ranking.

## Why Same-Dataset Comparison Is Needed

The review highlights that inconsistent datasets and protocols weaken fair comparison across studies. This project responds by comparing all implemented models under one shared dataset, split, input window, target, training budget, and metric suite.
