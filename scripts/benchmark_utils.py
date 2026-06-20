"""Shared utilities for benchmark validity checks."""

from __future__ import annotations

from dataclasses import dataclass

from torch import nn


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


@dataclass(frozen=True)
class ParameterAudit:
    mamba_param_count: int
    transformer_param_count: int
    param_diff_abs: int
    param_diff_pct: float
    param_tolerance_pct: float
    parameter_audit_passed: bool

    @property
    def audit_line(self) -> str:
        return (
            "[AUDIT] Mamba Params: "
            f"{self.mamba_param_count} | Transformer Params: {self.transformer_param_count} | "
            f"Diff: {self.param_diff_pct:.2f}%"
        )

    def as_row_metadata(self) -> dict[str, object]:
        return {
            "mamba_param_count": self.mamba_param_count,
            "transformer_param_count": self.transformer_param_count,
            "param_diff_abs": self.param_diff_abs,
            "param_diff_pct": self.param_diff_pct,
            "param_tolerance_pct": self.param_tolerance_pct,
            "parameter_audit_passed": self.parameter_audit_passed,
        }


def parameter_audit(mamba_model: nn.Module, transformer_model: nn.Module, tolerance: float = 0.05) -> ParameterAudit:
    mamba_params = count_trainable_parameters(mamba_model)
    transformer_params = count_trainable_parameters(transformer_model)
    diff_abs = abs(mamba_params - transformer_params)
    diff_pct = 100.0 * diff_abs / max(transformer_params, 1)
    tolerance_pct = 100.0 * tolerance
    return ParameterAudit(
        mamba_param_count=mamba_params,
        transformer_param_count=transformer_params,
        param_diff_abs=diff_abs,
        param_diff_pct=diff_pct,
        param_tolerance_pct=tolerance_pct,
        parameter_audit_passed=diff_pct <= tolerance_pct,
    )


def assert_parameter_equalization(mamba_model: nn.Module, transformer_model: nn.Module, tolerance: float = 0.05) -> tuple[int, int]:
    audit = parameter_audit(mamba_model, transformer_model, tolerance)
    print(audit.audit_line)
    if not audit.parameter_audit_passed:
        raise ValueError(
            "Parameter equalization failed.\n"
            f"Mamba Params: {audit.mamba_param_count}\n"
            f"Transformer Params: {audit.transformer_param_count}\n"
            f"Absolute Diff: {audit.param_diff_abs}\n"
            f"Percentage Diff: {audit.param_diff_pct:.2f}%\n"
            f"Allowed Tolerance: {audit.param_tolerance_pct:.2f}%\n"
            "Recommendation: adjust d_model, hidden_dim, or number of layers before making efficiency claims."
        )
    return audit.mamba_param_count, audit.transformer_param_count
