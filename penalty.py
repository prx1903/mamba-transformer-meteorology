"""Auxiliary differentiable penalty module for synthetic voltage targets.

Motivation and Related Work:
Modern data-driven meteorology includes systematic benchmarks such as
WeatherBench (Rasp et al., 2020), high-skill nowcasting systems such as DGMR
(Ravuri et al., 2021), and large-scale global forecasting systems such as
GraphCast (Lam et al., 2023) and Pangu-Weather (Bi et al., 2023). This module
is retained as a reproducible auxiliary loss for synthetic voltage experiments.
It is not evidence of certified behavior, field-use readiness, or a supported
improvement under the predefined Pareto criterion.
"""

from typing import Dict, Optional, Tuple

import torch
from torch import nn
import torch.nn.functional as F

from config import SystemConfig


class PhysicsPenaltyModule(nn.Module):
    """Vectorized deterministic penalty module for physics-regularized training.

    safe_outputs are detached and intended only for inference-time reporting.
    penalty_tensor stays differentiable and can be added directly to the loss.
    The penalty path uses tensor operations only: no .item(), no .data, no Python
    loops over samples, and no conversion of tensors to Python floats.
    """

    def __init__(self, cfg: SystemConfig) -> None:
        super().__init__()
        self.cfg = cfg

    def forward(
        self,
        raw_regression_pred: torch.Tensor,
        meteorology: torch.Tensor,
        class_logits: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        if raw_regression_pred.ndim == 1:
            voltage = raw_regression_pred.unsqueeze(1)
        elif raw_regression_pred.ndim == 2 and raw_regression_pred.shape[1] == 1:
            voltage = raw_regression_pred
        else:
            raise ValueError(f"Expected raw regression shape [batch, 1], got {tuple(raw_regression_pred.shape)}")

        if meteorology.ndim != 4 or meteorology.shape[-1] < 4:
            raise ValueError(
                "Expected meteorology shape [batch, seq_len, num_locations, num_features>=4], "
                f"got {tuple(meteorology.shape)}"
            )
        if meteorology.shape[0] != voltage.shape[0]:
            raise ValueError("Batch size mismatch between regression predictions and meteorology tensor")

        cfg = self.cfg
        temperature = meteorology[..., 0]
        wind_speed = meteorology[..., 2]
        pressure = meteorology[..., 3]

        wind_mean = wind_speed.flatten(start_dim=1).mean(dim=1, keepdim=True)
        wind_max = wind_speed.flatten(start_dim=1).amax(dim=1, keepdim=True)
        pressure_min = pressure.flatten(start_dim=1).amin(dim=1, keepdim=True)
        temperature_max = temperature.flatten(start_dim=1).amax(dim=1, keepdim=True)

        lower_violation = torch.relu(cfg.VOLTAGE_MIN - voltage)
        upper_violation = torch.relu(voltage - cfg.VOLTAGE_MAX)
        voltage_bound_penalty = cfg.voltage_bound_penalty_weight * (lower_violation.square() + upper_violation.square())
        voltage_bound_violation = (lower_violation > 0.0) | (upper_violation > 0.0)

        base_limit = torch.full_like(voltage, cfg.VOLTAGE_MAX)
        low_wind_limit = torch.full_like(voltage, cfg.VOLTAGE_HIGH_SAFE_LIMIT)
        extreme_wind_limit = torch.full_like(voltage, cfg.VOLTAGE_EXTREME_SAFE_LIMIT)
        wind_limit = torch.where(
            wind_max > cfg.WIND_EXTREME_THRESHOLD,
            extreme_wind_limit,
            torch.where(wind_mean < cfg.WIND_LOW_THRESHOLD, low_wind_limit, base_limit),
        )
        wind_voltage_violation_amount = torch.relu(voltage - wind_limit)
        wind_voltage_penalty = cfg.wind_voltage_penalty_weight * wind_voltage_violation_amount.square()
        wind_voltage_violation = wind_voltage_violation_amount > 0.0

        weather_risk_mask = (pressure_min < cfg.PRESSURE_LOW_THRESHOLD) | (temperature_max > cfg.TEMP_HIGH_THRESHOLD)
        weather_limit = torch.where(
            weather_risk_mask,
            torch.full_like(voltage, cfg.VOLTAGE_WEATHER_RISK_LIMIT),
            base_limit,
        )
        weather_risk_violation_amount = torch.relu(voltage - weather_limit)
        weather_risk_penalty = cfg.weather_risk_penalty_weight * weather_risk_violation_amount.square()
        weather_risk_violation = weather_risk_violation_amount > 0.0

        if class_logits is not None:
            if class_logits.ndim != 2 or class_logits.shape[0] != voltage.shape[0] or class_logits.shape[1] < 2:
                raise ValueError(f"Expected class logits shape [batch, num_classes>=2], got {tuple(class_logits.shape)}")
            extreme_probability = F.softmax(class_logits, dim=-1)[:, 1:2]
            extreme_confidence = torch.relu(extreme_probability - cfg.CLASSIFICATION_EXTREME_PROB_THRESHOLD)
            classification_regression_violation_amount = torch.relu(voltage - cfg.VOLTAGE_CLASS_RISK_LIMIT)
            classification_consistency_penalty = (
                cfg.classification_consistency_penalty_weight
                * extreme_confidence
                * classification_regression_violation_amount.square()
            )
            classification_regression_violation = (
                (extreme_confidence > 0.0) & (classification_regression_violation_amount > 0.0)
            )
            class_safe_limit = torch.where(
                extreme_probability.detach() > cfg.CLASSIFICATION_EXTREME_PROB_THRESHOLD,
                torch.full_like(voltage, cfg.VOLTAGE_CLASS_RISK_LIMIT),
                base_limit,
            )
        else:
            classification_consistency_penalty = torch.zeros_like(voltage)
            classification_regression_violation = torch.zeros_like(voltage, dtype=torch.bool)
            class_safe_limit = base_limit

        penalty_tensor = (
            voltage_bound_penalty
            + wind_voltage_penalty
            + weather_risk_penalty
            + classification_consistency_penalty
        )

        detached_voltage = voltage.detach()
        dynamic_upper_limit = torch.minimum(torch.minimum(wind_limit.detach(), weather_limit.detach()), class_safe_limit.detach())
        safe_outputs = torch.minimum(detached_voltage.clamp(min=cfg.VOLTAGE_MIN, max=cfg.VOLTAGE_MAX), dynamic_upper_limit)
        safe_outputs = safe_outputs.detach()

        violating_samples = (penalty_tensor.detach() > 0.0).float()
        diagnostics = {
            "voltage_bound_violation": voltage_bound_violation.detach(),
            "wind_voltage_violation": wind_voltage_violation.detach(),
            "weather_risk_violation": weather_risk_violation.detach(),
            "classification_regression_violation": classification_regression_violation.detach(),
            "violation_rate": violating_samples.mean().detach(),
            "mean_penalty": penalty_tensor.detach().mean(),
            "max_penalty": penalty_tensor.detach().amax(),
            "number_of_violating_samples": violating_samples.sum().detach(),
        }

        return safe_outputs, penalty_tensor, diagnostics
