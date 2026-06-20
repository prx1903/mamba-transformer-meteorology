import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset

from config import SystemConfig


REPORTS_DIR = Path("outputs") / "reports"
FEATURE_NAMES = ("temperature", "humidity", "wind_speed", "pressure")


class SyntheticMeteorologyDataset(Dataset):
    """Deterministic synthetic benchmark dataset."""

    target_type = "voltage"
    dataset_mode = "synthetic"

    def __init__(self, num_samples: int, cfg: SystemConfig, seed: int) -> None:
        super().__init__()
        self.cfg = cfg
        self.num_samples = num_samples
        self.seed = seed

        generator = torch.Generator().manual_seed(seed)
        random.seed(seed)

        samples = []
        regression_targets = []
        class_targets = []

        for _ in range(num_samples):
            x, y_reg, y_cls = self._generate_one(generator)
            samples.append(x)
            regression_targets.append(y_reg)
            class_targets.append(y_cls)

        self.x = torch.stack(samples, dim=0).float()
        self.y_regression = torch.stack(regression_targets, dim=0).float()
        self.labels = torch.stack(class_targets, dim=0).long()

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.x[index], self.y_regression[index], self.labels[index]

    def _generate_one(self, generator: torch.Generator) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cfg = self.cfg
        time = torch.linspace(0.0, 1.0, cfg.seq_len).unsqueeze(1)
        location_offsets = torch.linspace(-1.5, 1.5, cfg.num_locations).unsqueeze(0)

        phase = torch.rand((), generator=generator)
        base_temperature = 18.0 + 10.0 * torch.rand((), generator=generator)
        daily_cycle = 4.0 * torch.sin(2.0 * math.pi * (time + phase))
        temperature_noise = 0.8 * torch.randn(cfg.seq_len, cfg.num_locations, generator=generator)
        temperature = base_temperature + daily_cycle + location_offsets + temperature_noise

        humidity_noise = 4.0 * torch.randn(cfg.seq_len, cfg.num_locations, generator=generator)
        humidity = 72.0 - 1.15 * (temperature - 20.0) + humidity_noise
        humidity = humidity.clamp(15.0, 100.0)

        wind_base = 3.0 + 4.0 * torch.rand((), generator=generator)
        wind_cycle = 1.0 * torch.sin(2.0 * math.pi * (time + 0.25 * phase))
        wind_noise = 0.8 * torch.randn(cfg.seq_len, cfg.num_locations, generator=generator)
        wind_speed = (wind_base + wind_cycle + wind_noise).clamp_min(0.0)

        pressure_base = cfg.PRESSURE_NOMINAL + 7.0 * torch.randn((), generator=generator)
        pressure_wave = 2.0 * torch.sin(2.0 * math.pi * (time + phase + 0.15))
        pressure_noise = 1.4 * torch.randn(cfg.seq_len, cfg.num_locations, generator=generator)
        pressure = pressure_base + pressure_wave + pressure_noise

        is_injected_extreme = torch.rand((), generator=generator) < cfg.extreme_event_probability
        if bool(is_injected_extreme):
            center = 0.15 + 0.70 * torch.rand((), generator=generator)
            width = 0.04 + 0.05 * torch.rand((), generator=generator)
            storm_envelope = torch.exp(-((time - center) ** 2) / (2.0 * width**2))
            location_gain = 0.65 + 0.70 * torch.rand(1, cfg.num_locations, generator=generator)

            wind_spike = (12.0 + 10.0 * torch.rand((), generator=generator)) * storm_envelope * location_gain
            pressure_drop = (18.0 + 18.0 * torch.rand((), generator=generator)) * storm_envelope * location_gain
            wind_speed = wind_speed + wind_spike
            pressure = pressure - pressure_drop

            heatwave = torch.rand((), generator=generator) < 0.35
            if bool(heatwave):
                temperature = temperature + 6.0 + 5.0 * storm_envelope

        x = torch.stack([temperature, humidity, wind_speed, pressure], dim=-1)

        temperature_mean = temperature.mean()
        wind_mean = wind_speed.mean()
        pressure_mean = pressure.mean()

        voltage = (
            cfg.BASE_VOLTAGE
            - cfg.alpha_temp * torch.relu(temperature_mean - cfg.TEMP_COMFORT)
            - cfg.alpha_wind * torch.relu(wind_mean - cfg.WIND_NOMINAL)
            - cfg.alpha_pressure * torch.relu(torch.tensor(cfg.PRESSURE_NOMINAL) - pressure_mean)
            + cfg.voltage_noise_std * torch.randn((), generator=generator)
        )

        extreme_event = (
            (wind_speed.max() > cfg.WIND_EXTREME_THRESHOLD)
            | (pressure.min() < cfg.PRESSURE_LOW_THRESHOLD)
            | (temperature.max() > cfg.TEMP_HIGH_THRESHOLD)
        )

        return x, voltage.reshape(1), extreme_event.long()


class RealMeteorologyDataset(Dataset):
    """Windowed real tabular meteorology dataset."""

    dataset_mode = "real"

    def __init__(
        self,
        samples: Sequence[torch.Tensor],
        regression_targets: Sequence[float],
        class_targets: Sequence[int],
        split_name: str,
        target_type: str,
    ) -> None:
        super().__init__()
        if not samples:
            raise ValueError(f"No real-data windows were created for split '{split_name}'.")
        self.x = torch.stack(list(samples), dim=0).float()
        self.y_regression = torch.tensor(regression_targets, dtype=torch.float32).reshape(-1, 1)
        self.labels = torch.tensor(class_targets, dtype=torch.long)
        self.split_name = split_name
        self.target_type = target_type
        self.num_samples = len(samples)
        self.num_locations = int(self.x.shape[2])

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.x[index], self.y_regression[index], self.labels[index]


def create_train_val_datasets(cfg: SystemConfig) -> Tuple[SyntheticMeteorologyDataset, SyntheticMeteorologyDataset]:
    train_dataset = SyntheticMeteorologyDataset(cfg.train_samples, cfg, seed=cfg.seed)
    val_dataset = SyntheticMeteorologyDataset(cfg.val_samples, cfg, seed=cfg.seed + 10_000)
    return train_dataset, val_dataset


def create_train_calibration_test_datasets(
    cfg: SystemConfig,
) -> Tuple[SyntheticMeteorologyDataset, SyntheticMeteorologyDataset, SyntheticMeteorologyDataset]:
    train_dataset = SyntheticMeteorologyDataset(cfg.train_samples, cfg, seed=cfg.seed)
    calibration_dataset = SyntheticMeteorologyDataset(getattr(cfg, "calibration_samples", cfg.val_samples), cfg, seed=cfg.seed + 10_000)
    test_dataset = SyntheticMeteorologyDataset(getattr(cfg, "test_samples", cfg.val_samples), cfg, seed=cfg.seed + 20_000)
    return train_dataset, calibration_dataset, test_dataset


def create_datasets(cfg: SystemConfig) -> Tuple[Dataset, Dataset, Dataset]:
    if cfg.dataset_mode == "synthetic":
        return create_train_calibration_test_datasets(cfg)
    if cfg.dataset_mode == "real":
        return create_real_datasets(cfg)
    raise ValueError("dataset_mode must be 'synthetic' or 'real'.")


def compute_class_weights(dataset: Dataset, num_classes: int = 2) -> torch.Tensor:
    labels = getattr(dataset, "labels")
    counts = torch.bincount(labels, minlength=num_classes).float()
    total = counts.sum()
    return torch.where(counts > 0, total / (num_classes * counts), torch.zeros_like(counts))


def create_real_datasets(cfg: SystemConfig) -> Tuple[RealMeteorologyDataset, RealMeteorologyDataset, RealMeteorologyDataset]:
    pd = import_pandas()
    raw_path = Path(cfg.real_data_path)
    if not raw_path.exists():
        raise FileNotFoundError(f"Real data file not found. Place CSV at {cfg.real_data_path} or pass --real-data-path.")

    df = load_real_frame(pd, raw_path)
    validate_real_columns(df, cfg)
    if not cfg.real_target_column:
        raise ValueError("A real target column must be provided when using real dataset mode. Synthetic targets cannot be mixed with real covariates.")
    df = prepare_real_frame(pd, df, cfg)
    split_frames = chronological_split(df, cfg)
    cleaned_frames, quality = clean_real_splits(pd, split_frames, cfg)

    feature_columns = real_feature_columns(cfg)
    train_frame = cleaned_frames["train"]
    normalization_stats = compute_normalization_stats(train_frame, feature_columns)
    thresholds = compute_extreme_thresholds(train_frame, cfg)
    target_type = cfg.real_target_type if cfg.real_target_type else cfg.real_target_column

    datasets = []
    split_summaries: Dict[str, Dict[str, float]] = {}
    for split_name in ("train", "calibration", "test"):
        samples, targets, labels = build_real_windows(
            cleaned_frames[split_name],
            cfg,
            normalization_stats,
            thresholds,
        )
        dataset = RealMeteorologyDataset(samples, targets, labels, split_name, target_type)
        datasets.append(dataset)
        split_summaries[split_name] = {
            "window_count": float(len(dataset)),
            "extreme_ratio": float(dataset.labels.float().mean().item()),
            "target_mean": float(dataset.y_regression.mean().item()),
            "target_std": float(dataset.y_regression.std(unbiased=False).item()),
        }

    cfg.num_locations = 1
    cfg.seq_len = cfg.real_seq_len

    write_real_reports(cfg, df, cleaned_frames, quality, normalization_stats, thresholds, split_summaries, target_type)
    return datasets[0], datasets[1], datasets[2]


def import_pandas() -> Any:
    try:
        import pandas as pd
    except Exception as error:
        raise ImportError("Real-data mode requires pandas. Install with: pip install pandas pyarrow") from error
    return pd


def load_real_frame(pd: Any, path: Path) -> Any:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    raise ValueError("real_data_path must point to a CSV or parquet file.")


def real_feature_columns(cfg: SystemConfig) -> List[str]:
    return [
        cfg.real_temperature_column,
        cfg.real_humidity_column,
        cfg.real_wind_speed_column,
        cfg.real_pressure_column,
    ]


def validate_real_columns(df: Any, cfg: SystemConfig) -> None:
    required = [cfg.real_timestamp_column, *real_feature_columns(cfg)]
    if cfg.real_target_column:
        required.append(cfg.real_target_column)
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(
            "Missing required real-data columns: "
            + ", ".join(missing)
            + ". Update the corresponding real_*_column config fields."
        )


def prepare_real_frame(pd: Any, df: Any, cfg: SystemConfig) -> Any:
    frame = df.copy()
    frame[cfg.real_timestamp_column] = pd.to_datetime(frame[cfg.real_timestamp_column], errors="coerce")
    frame = frame.dropna(subset=[cfg.real_timestamp_column])
    if cfg.real_location_column not in frame.columns:
        frame[cfg.real_location_column] = "__single_location__"
    frame = frame.sort_values([cfg.real_timestamp_column, cfg.real_location_column]).reset_index(drop=True)
    return frame


def chronological_split(df: Any, cfg: SystemConfig) -> Dict[str, Any]:
    total_ratio = cfg.real_train_ratio + cfg.real_calibration_ratio + cfg.real_test_ratio
    if abs(total_ratio - 1.0) > 1.0e-6:
        raise ValueError("real_train_ratio + real_calibration_ratio + real_test_ratio must equal 1.")
    timestamps = list(df[cfg.real_timestamp_column].drop_duplicates().sort_values())
    if len(timestamps) < 3:
        raise ValueError("Real-data mode requires at least three unique timestamps.")
    train_end = max(1, int(len(timestamps) * cfg.real_train_ratio))
    calibration_end = max(train_end + 1, int(len(timestamps) * (cfg.real_train_ratio + cfg.real_calibration_ratio)))
    calibration_end = min(calibration_end, len(timestamps) - 1)
    train_times = set(timestamps[:train_end])
    calibration_times = set(timestamps[train_end:calibration_end])
    test_times = set(timestamps[calibration_end:])
    return {
        "train": df[df[cfg.real_timestamp_column].isin(train_times)].copy(),
        "calibration": df[df[cfg.real_timestamp_column].isin(calibration_times)].copy(),
        "test": df[df[cfg.real_timestamp_column].isin(test_times)].copy(),
    }


def clean_real_splits(pd: Any, split_frames: Dict[str, Any], cfg: SystemConfig) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    cleaned: Dict[str, Any] = {}
    quality: Dict[str, Any] = {}
    columns = [*real_feature_columns(cfg)]
    if cfg.real_target_column:
        columns.append(cfg.real_target_column)
    if cfg.real_precipitation_column in split_frames["train"].columns:
        columns.append(cfg.real_precipitation_column)

    for split_name, frame in split_frames.items():
        missing_before = frame[columns].isna().sum().to_dict()
        parts = []
        for _, group in frame.groupby(cfg.real_location_column, sort=False):
            group = group.sort_values(cfg.real_timestamp_column).copy()
            if cfg.real_missing_strategy == "interpolate":
                group[columns] = group[columns].interpolate(method="linear", limit_direction="both")
                group[columns] = group[columns].ffill().bfill()
            parts.append(group)
        clean = pd.concat(parts, axis=0).sort_values([cfg.real_timestamp_column, cfg.real_location_column]).reset_index(drop=True)
        missing_after = clean[columns].isna().sum().to_dict()
        clean = clean.dropna(subset=columns)
        cleaned[split_name] = clean
        quality[split_name] = {
            "rows_before": int(len(frame)),
            "rows_after": int(len(clean)),
            "missing_before": {key: int(value) for key, value in missing_before.items()},
            "missing_after": {key: int(value) for key, value in missing_after.items()},
        }
    return cleaned, quality


def compute_normalization_stats(train_frame: Any, feature_columns: Sequence[str]) -> Dict[str, Dict[str, float]]:
    mean = train_frame[list(feature_columns)].mean()
    std = train_frame[list(feature_columns)].std().replace(0.0, 1.0).fillna(1.0)
    return {
        "mean": {column: float(mean[column]) for column in feature_columns},
        "std": {column: float(std[column]) for column in feature_columns},
    }


def compute_extreme_thresholds(train_frame: Any, cfg: SystemConfig) -> Dict[str, Optional[float]]:
    q = cfg.real_extreme_quantile
    thresholds: Dict[str, Optional[float]] = {
        "temperature_high": float(train_frame[cfg.real_temperature_column].quantile(q)),
        "wind_speed_high": float(train_frame[cfg.real_wind_speed_column].quantile(q)),
        "pressure_low": float(train_frame[cfg.real_pressure_column].quantile(1.0 - q)),
        "precipitation_high": None,
    }
    if cfg.real_precipitation_column in train_frame.columns:
        thresholds["precipitation_high"] = float(train_frame[cfg.real_precipitation_column].quantile(q))
    return thresholds


def compute_risk_stats(train_frame: Any, cfg: SystemConfig, thresholds: Dict[str, Optional[float]]) -> Dict[str, float]:
    return {
        "temperature_center": float(train_frame[cfg.real_temperature_column].mean()),
        "wind_center": float(train_frame[cfg.real_wind_speed_column].mean()),
        "pressure_center": float(train_frame[cfg.real_pressure_column].mean()),
        "precipitation_center": float(train_frame[cfg.real_precipitation_column].mean()) if cfg.real_precipitation_column in train_frame.columns else 0.0,
        "temperature_high": float(thresholds["temperature_high"]),
        "wind_speed_high": float(thresholds["wind_speed_high"]),
        "pressure_low": float(thresholds["pressure_low"]),
        "precipitation_high": float(thresholds["precipitation_high"]) if thresholds["precipitation_high"] is not None else 1.0,
    }


def build_real_windows(
    frame: Any,
    cfg: SystemConfig,
    normalization_stats: Dict[str, Dict[str, float]],
    thresholds: Dict[str, Optional[float]],
) -> Tuple[List[torch.Tensor], List[float], List[int]]:
    if not cfg.real_target_column:
        raise ValueError("A real target column must be provided when using real dataset mode. Synthetic targets cannot be mixed with real covariates.")
    samples: List[torch.Tensor] = []
    targets: List[float] = []
    labels: List[int] = []
    feature_columns = real_feature_columns(cfg)
    required_length = cfg.real_seq_len + cfg.real_prediction_horizon

    for _, group in frame.groupby(cfg.real_location_column, sort=False):
        group = group.sort_values(cfg.real_timestamp_column).reset_index(drop=True)
        if len(group) < required_length:
            continue
        raw_features = group[feature_columns].astype(float).copy()
        if cfg.normalize_real_features:
            for column in feature_columns:
                raw_features[column] = (raw_features[column] - normalization_stats["mean"][column]) / (normalization_stats["std"][column] + 1.0e-8)
        feature_values = raw_features.to_numpy(dtype="float32")

        for start in range(0, len(group) - required_length + 1):
            end = start + cfg.real_seq_len
            target_index = end + cfg.real_prediction_horizon - 1
            target_row = group.iloc[target_index]
            window = torch.tensor(feature_values[start:end], dtype=torch.float32).unsqueeze(1)
            target_value = float(target_row[cfg.real_target_column])
            samples.append(window)
            targets.append(target_value)
            labels.append(int(is_extreme_row(target_row, cfg, thresholds)))
    return samples, targets, labels


def component(value: float, center: float, high: float) -> float:
    return max(0.0, min(1.0, (value - center) / (high - center + 1.0e-8)))


def risk_index(row: Any, cfg: SystemConfig, risk_stats: Dict[str, float]) -> float:
    pieces = [
        component(float(row[cfg.real_temperature_column]), risk_stats["temperature_center"], risk_stats["temperature_high"]),
        component(float(row[cfg.real_wind_speed_column]), risk_stats["wind_center"], risk_stats["wind_speed_high"]),
        component(risk_stats["pressure_center"] - float(row[cfg.real_pressure_column]), 0.0, risk_stats["pressure_center"] - risk_stats["pressure_low"]),
    ]
    if cfg.real_precipitation_column in row.index:
        pieces.append(component(float(row[cfg.real_precipitation_column]), risk_stats["precipitation_center"], risk_stats["precipitation_high"]))
    return float(sum(pieces) / len(pieces))


def is_extreme_row(row: Any, cfg: SystemConfig, thresholds: Dict[str, Optional[float]]) -> bool:
    extreme = (
        float(row[cfg.real_wind_speed_column]) >= float(thresholds["wind_speed_high"])
        or float(row[cfg.real_temperature_column]) >= float(thresholds["temperature_high"])
        or float(row[cfg.real_pressure_column]) <= float(thresholds["pressure_low"])
    )
    if thresholds["precipitation_high"] is not None and cfg.real_precipitation_column in row.index:
        extreme = extreme or float(row[cfg.real_precipitation_column]) >= float(thresholds["precipitation_high"])
    return bool(extreme)


def write_real_reports(
    cfg: SystemConfig,
    raw_frame: Any,
    cleaned_frames: Dict[str, Any],
    quality: Dict[str, Any],
    normalization_stats: Dict[str, Dict[str, float]],
    thresholds: Dict[str, Optional[float]],
    split_summaries: Dict[str, Dict[str, float]],
    target_type: str,
) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "real_extreme_thresholds.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")
    (REPORTS_DIR / "real_data_normalization_stats.json").write_text(json.dumps(normalization_stats, indent=2), encoding="utf-8")

    location_count = int(raw_frame[cfg.real_location_column].nunique()) if cfg.real_location_column in raw_frame.columns else 1
    date_min = str(raw_frame[cfg.real_timestamp_column].min())
    date_max = str(raw_frame[cfg.real_timestamp_column].max())
    columns_used = [cfg.real_timestamp_column, cfg.real_location_column, *real_feature_columns(cfg)]
    if cfg.real_precipitation_column in raw_frame.columns:
        columns_used.append(cfg.real_precipitation_column)
    if cfg.real_target_column:
        columns_used.append(cfg.real_target_column)

    quality_text = [
        "# Real Data Quality Report",
        "",
        f"- Row count: {len(raw_frame)}",
        f"- Date range: {date_min} to {date_max}",
        f"- Columns used: {columns_used}",
        f"- Number of source locations: {location_count}",
        "- Window construction: per-location windows with `num_locations=1`.",
        "",
        "## Missing Values",
    ]
    for split_name, info in quality.items():
        quality_text.extend(
            [
                f"### {split_name}",
                f"- Rows before cleaning: {info['rows_before']}",
                f"- Rows after cleaning: {info['rows_after']}",
                f"- Missing before: {info['missing_before']}",
                f"- Missing after: {info['missing_after']}",
            ]
        )
    quality_text.extend(["", "## Split Summaries"])
    for split_name, summary in split_summaries.items():
        quality_text.append(f"- {split_name}: {summary}")
    (REPORTS_DIR / "real_data_quality_report.md").write_text("\n".join(quality_text), encoding="utf-8")

    real_report = f"""# Real Data Preparation Audit

- Dataset mode: real
- Data source: {cfg.real_data_source}
- Data source path: {cfg.real_data_path}
- Feature columns: {real_feature_columns(cfg)}
- Target type: {target_type}
- Target construction: provided column
- Extreme labels: thresholds computed only from the training split
- Chronological split: train={cfg.real_train_ratio}, calibration={cfg.real_calibration_ratio}, test={cfg.real_test_ratio}
- Missing value handling: {cfg.real_missing_strategy}, applied within each split
- Normalization: train-split mean/std only, then applied to all splits
- Source locations: {location_count}
- Model num_locations in real mode: 1

## Split Summaries

{json.dumps(split_summaries, indent=2)}

## Leakage Prevention Summary

- No random split is used for real mode.
- Extreme thresholds are computed only from the training split.
- Normalization statistics are computed only from the training split.
- Classification threshold must be selected only on calibration and then frozen for test.

## Limitations

This benchmark evaluates sequence-processing behavior on user-provided tabular meteorological data. It does not establish operational generalization.
"""
    (REPORTS_DIR / "real_data_report.md").write_text(real_report, encoding="utf-8")
