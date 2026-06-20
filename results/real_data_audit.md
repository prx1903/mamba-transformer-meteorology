# Real Data Audit

## Source & Preprocessing

- Input path: `data/raw/open_meteo_weather.csv`
- Output path: `data/processed/open_meteo_weather_prepared.csv`
- Dataset mode: real
- Data source: open_meteo
- Data source path: `data/processed/open_meteo_weather_prepared.csv`
- Source mode: Open-Meteo weather-only
- Target type: weather_only
- Regression target column: `target_temperature_next`
- Target construction: next-step observed temperature at horizon=1, provided as a prepared column
- Feature columns: ['temperature', 'humidity', 'wind_speed', 'pressure']
- Columns selected during preparation: ['timestamp', 'temperature', 'humidity', 'wind_speed', 'pressure', 'precipitation', 'location', 'target_temperature_next']
- Columns used for quality checks: ['timestamp', 'location', 'temperature', 'humidity', 'wind_speed', 'pressure', 'precipitation', 'target_temperature_next']
- Raw rows: 2160
- Prepared rows: 2159
- Dropped rows without future target: 1
- Row count after preparation: 2159
- Locations: ['istanbul']
- Number of source locations: 1
- Model num_locations in real mode: 1
- Window construction: per-location windows with `num_locations=1`
- Preparation date range: 2023-01-01 00:00:00 to 2023-03-31 23:00:00
- Quality-check date range: 2023-01-01 00:00:00 to 2023-03-31 22:00:00
- Chronological split: train=0.7, calibration=0.15, test=0.15
- Missing value handling: interpolate, applied within each split
- Normalization: train-split mean/std only, then applied to all splits
- Extreme labels: thresholds computed only from the training split

## Data Quality

### Missing Values

#### train

- Rows before cleaning: 1511
- Rows after cleaning: 1511
- Missing before: {'temperature': 0, 'humidity': 0, 'wind_speed': 0, 'pressure': 0, 'target_temperature_next': 0, 'precipitation': 0}
- Missing after: {'temperature': 0, 'humidity': 0, 'wind_speed': 0, 'pressure': 0, 'target_temperature_next': 0, 'precipitation': 0}

#### calibration

- Rows before cleaning: 324
- Rows after cleaning: 324
- Missing before: {'temperature': 0, 'humidity': 0, 'wind_speed': 0, 'pressure': 0, 'target_temperature_next': 0, 'precipitation': 0}
- Missing after: {'temperature': 0, 'humidity': 0, 'wind_speed': 0, 'pressure': 0, 'target_temperature_next': 0, 'precipitation': 0}

#### test

- Rows before cleaning: 324
- Rows after cleaning: 324
- Missing before: {'temperature': 0, 'humidity': 0, 'wind_speed': 0, 'pressure': 0, 'target_temperature_next': 0, 'precipitation': 0}
- Missing after: {'temperature': 0, 'humidity': 0, 'wind_speed': 0, 'pressure': 0, 'target_temperature_next': 0, 'precipitation': 0}

### Split Summaries

```json
{
  "train": {
    "window_count": 1463.0,
    "extreme_ratio": 0.3137388825416565,
    "target_mean": 7.533560752868652,
    "target_std": 3.942096471786499
  },
  "calibration": {
    "window_count": 276.0,
    "extreme_ratio": 0.8152173757553101,
    "target_mean": 10.18079662322998,
    "target_std": 3.0865581035614014
  },
  "test": {
    "window_count": 276.0,
    "extreme_ratio": 0.54347825050354,
    "target_mean": 8.856884002685547,
    "target_std": 3.7756643295288086
  }
}
```

## Leakage Controls

- Rows are sorted chronologically within each location.
- The target is a future observed weather variable, not a synthetic non-weather target.
- No random split is performed in preprocessing.
- Train/calibration/test chronological splitting is handled later by `dataset.py`.
- No random split is used for real mode.
- Extreme thresholds are computed only from the training split.
- Normalization statistics are computed only from the training split.
- Classification threshold must be selected only on calibration and then frozen for test.

## Limitations

- This prepared file supports weather-only forecasting.
- It does not contain load, demand, generation, or grid-operation targets.
- It does not establish operational generalization.
- Do not use it to claim deployment readiness, safety behavior, or non-weather prediction.
