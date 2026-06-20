from dataclasses import replace
from pathlib import Path

import pandas as pd
import torch

import dataset
from config import CONFIG
from model import MeteorologySequenceModel
from penalty import PhysicsPenaltyModule


def test_synthetic_dataset_shapes():
    cfg = replace(
        CONFIG,
        train_samples=8,
        calibration_samples=4,
        test_samples=4,
        seq_len=12,
        num_locations=2,
        local_cpu_smoke_mode=True,
    )
    train_set, calibration_set, test_set = dataset.create_datasets(cfg)

    assert len(train_set) == 8
    assert len(calibration_set) == 4
    assert len(test_set) == 4
    features, regression, label = train_set[0]
    assert features.shape == (12, 2, 4)
    assert regression.shape == (1,)
    assert label.ndim == 0


def test_cpu_fallback_model_forward_shapes():
    cfg = replace(
        CONFIG,
        hidden_dim=16,
        num_blocks=1,
        seq_len=8,
        num_locations=2,
        local_cpu_smoke_mode=True,
    )
    model = MeteorologySequenceModel(cfg)
    batch = torch.randn(3, 8, 2, 4)
    regression, classification = model(batch)

    assert regression.shape == (3, 1)
    assert classification.shape == (3, 2)
    assert model.uses_real_mamba is False


def test_penalty_remains_differentiable():
    cfg = replace(CONFIG, num_locations=2)
    module = PhysicsPenaltyModule(cfg)
    predictions = torch.full((2, 1), 1.25, requires_grad=True)
    meteorology = torch.randn(2, 8, 2, 4)
    logits = torch.randn(2, 2, requires_grad=True)

    safe, penalty, diagnostics = module(predictions, meteorology, logits)
    penalty.mean().backward()

    assert safe.requires_grad is False
    assert predictions.grad is not None
    assert float(diagnostics["violation_rate"]) > 0.0


def test_curated_open_meteo_data_is_chronological():
    path = (
        Path(__file__).resolve().parents[1]
        / "data"
        / "processed"
        / "open_meteo_weather_prepared.csv"
    )
    frame = pd.read_csv(path, parse_dates=["timestamp"])

    assert len(frame) == 2159
    assert frame["timestamp"].is_monotonic_increasing
    assert frame["target_temperature_next"].notna().all()
    assert set(["temperature", "humidity", "wind_speed", "pressure"]).issubset(
        frame.columns
    )

