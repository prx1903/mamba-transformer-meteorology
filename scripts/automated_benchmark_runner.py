"""Evidence-aware benchmark runner.

This benchmark runner validates evidence and does not modify the predictive model.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import os
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
RESULTS_DIR = PROJECT_ROOT / "outputs" / "results"
RUNNER_LOGS_DIR = REPORTS_DIR / "runner_logs"
PROJECT_TITLE = "Mamba vs TransformerEncoder for Meteorological Time-Series Modeling: Performance and Efficiency Evaluation"


@dataclass
class RunnerState:
    device: str = "unknown"
    cuda_available: bool = False
    gpu_name: str = "unavailable"
    total_vram_mb: float = math.nan
    mamba_importable: bool = False
    real_mamba_executable: bool = False
    nvml_available: bool = False
    project_root: str = str(PROJECT_ROOT)
    reports_dir: str = str(REPORTS_DIR)
    results_dir: str = str(RESULTS_DIR)
    failures: List[str] = field(default_factory=list)
    executed_actions: List[Dict[str, Any]] = field(default_factory=list)
    generated_files: List[str] = field(default_factory=list)
    allowed_claims: List[str] = field(default_factory=list)
    forbidden_claims: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    torch_version: str = "unavailable"
    nvml_reason: str = ""
    benchmark_scripts_present: bool = False


@dataclass
class BenchmarkAction:
    name: str
    command: List[str]
    purpose: str
    required_cuda: bool
    required_mamba: bool
    required_nvml: bool
    max_retries: int


@dataclass
class ActionResult:
    action_name: str
    command: List[str]
    return_code: int
    stdout_path: str
    stderr_path: str
    status: str
    failure_reason: str
    generated_csv: str = ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evidence-aware benchmark runner for the Mamba vs TransformerEncoder for Meteorological Time-Series Modeling: Performance and Efficiency Evaluation."
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-complexity", action="store_true")
    parser.add_argument("--skip-energy", action="store_true")
    parser.add_argument("--force-cpu-smoke", action="store_true")
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--initial-batch-size", type=int, default=8)
    parser.add_argument("--strict", action="store_true")
    return parser.parse_args()


def bool_from_text(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def safe_float(value: Any) -> float:
    try:
        if value is None or str(value).strip() == "":
            return math.nan
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def safe_int(value: Any) -> int:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return -1


def command_to_text(command: Sequence[str]) -> str:
    return " ".join(command)


def read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as csv_file:
        return list(csv.DictReader(csv_file))


def missing_columns(rows: Sequence[Dict[str, str]], required: Sequence[str]) -> List[str]:
    if not rows:
        return list(required)
    return [column for column in required if column not in rows[0]]


def json_sanitize(value: Any) -> Any:
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {key: json_sanitize(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_sanitize(item) for item in value]
    if isinstance(value, tuple):
        return [json_sanitize(item) for item in value]
    return value


def write_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(json_sanitize(payload), indent=2, allow_nan=False), encoding="utf-8")


def append_unique(items: List[str], value: str) -> None:
    if value not in items:
        items.append(value)


def detect_failure_reason(stdout: str, stderr: str, return_code: int) -> str:
    text = f"{stdout}\n{stderr}".lower()
    if "mambafallback" in text:
        return "fallback_used"
    if "cuda out of memory" in text or "out of memory" in text:
        return "oom"
    if "importerror" in text or "no module named 'mamba_ssm'" in text or "mamba-ssm is required" in text:
        return "mamba_import_error"
    if "nvml" in text:
        return "nvml_issue"
    if return_code != 0:
        return "command_failed"
    return ""


def generated_csv_for_action(action_name: str) -> str:
    if "complexity" in action_name:
        return str(REPORTS_DIR / "complexity_benchmark.csv")
    if "energy" in action_name:
        return str(REPORTS_DIR / "energy_benchmark.csv")
    return ""


def markdown_list(items: Sequence[str]) -> str:
    if not items:
        return "- none"
    return "\n".join(f"- {item}" for item in items)


class BenchmarkRunner:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.state = RunnerState()
        self.actions: List[BenchmarkAction] = []
        self.complexity_summary: Dict[str, Any] = {}
        self.energy_summary: Dict[str, Any] = {}
        self.pareto_summary: Dict[str, Any] = {}
        self.threshold_summary: Dict[str, Any] = {}

    def inspect_environment(self) -> None:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        RUNNER_LOGS_DIR.mkdir(parents=True, exist_ok=True)

        try:
            import torch

            self.state.torch_version = torch.__version__
            self.state.cuda_available = bool(torch.cuda.is_available()) and not self.args.force_cpu_smoke
            self.state.device = "cuda" if self.state.cuda_available else "cpu"
            if self.state.cuda_available:
                props = torch.cuda.get_device_properties(0)
                self.state.gpu_name = props.name
                self.state.total_vram_mb = props.total_memory / (1024.0 * 1024.0)
        except Exception as error:
            self.state.failures.append(f"PyTorch environment inspection failed: {error}")
            self.state.device = "unavailable"

        self.state.mamba_importable = importlib.util.find_spec("mamba_ssm") is not None
        self.state.real_mamba_executable = self._test_real_mamba_execution()
        self.state.nvml_available, self.state.nvml_reason = self._inspect_nvml()

        complexity_script = PROJECT_ROOT / "scripts" / "benchmark_complexity.py"
        energy_script = PROJECT_ROOT / "scripts" / "benchmark_energy.py"
        self.state.benchmark_scripts_present = complexity_script.exists() and energy_script.exists()
        if not complexity_script.exists():
            self.state.failures.append("Missing scripts/benchmark_complexity.py")
        if not energy_script.exists():
            self.state.failures.append("Missing scripts/benchmark_energy.py")

        if not self.state.cuda_available:
            self.state.warnings.append("CUDA unavailable; strict real Mamba benchmark actions will not run.")
            append_unique(self.state.forbidden_claims, "Real Mamba runtime, memory, and energy efficiency claims are unsupported without CUDA execution.")
        if self.state.cuda_available and not self.state.real_mamba_executable:
            self.state.warnings.append("Real Mamba execution test failed; strict Mamba benchmark actions will not run.")
            append_unique(self.state.forbidden_claims, "Real Mamba benchmark claims are unsupported because real Mamba did not execute.")
        if not self.state.nvml_available:
            self.state.warnings.append("NVML unavailable; measured energy efficiency cannot be claimed.")
            append_unique(self.state.forbidden_claims, "Measured energy efficiency is unsupported without NVML power measurements.")

    def _test_real_mamba_execution(self) -> bool:
        if not self.state.cuda_available or not self.state.mamba_importable:
            return False
        try:
            import torch
            from config import CONFIG
            from mamba_ssm import Mamba

            hidden_dim = int(CONFIG.hidden_dim)
            x = torch.randn(2, 64, hidden_dim, device="cuda")
            model = Mamba(
                d_model=hidden_dim,
                d_state=int(CONFIG.mamba_d_state),
                d_conv=int(CONFIG.mamba_d_conv),
                expand=int(CONFIG.mamba_expand),
            ).cuda().eval()
            with torch.no_grad():
                y = model(x)
            ok = tuple(y.shape) == (2, 64, hidden_dim)
            del x, y, model
            torch.cuda.empty_cache()
            return bool(ok)
        except Exception as error:
            self.state.failures.append(f"Real Mamba execution test failed: {error}")
            return False

    def _inspect_nvml(self) -> Tuple[bool, str]:
        if not self.state.cuda_available:
            return False, "CUDA unavailable"
        try:
            import pynvml

            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            _ = pynvml.nvmlDeviceGetPowerUsage(handle)
            pynvml.nvmlShutdown()
            return True, ""
        except Exception as error:
            try:
                import pynvml

                pynvml.nvmlShutdown()
            except Exception:
                pass
            return False, str(error)

    def plan_actions(self) -> List[BenchmarkAction]:
        self.actions = []
        py = sys.executable
        max_seq = str(self.args.max_seq_len)
        batch = str(self.args.initial_batch_size)

        if self.args.force_cpu_smoke:
            self.actions.append(
                BenchmarkAction(
                    name="complexity_cpu_smoke",
                    command=[
                        py,
                        "scripts/benchmark_complexity.py",
                        "--force-cpu",
                        "--batch-size",
                        "1",
                        "--max-seq-len",
                        str(min(self.args.max_seq_len, 96)),
                        "--warmup-iters",
                        "1",
                        "--measured-iters",
                        "2",
                    ],
                    purpose="CPU fallback smoke test; not valid for real Mamba claims.",
                    required_cuda=False,
                    required_mamba=False,
                    required_nvml=False,
                    max_retries=0,
                )
            )
            return self.actions

        can_run_real_mamba = self.state.cuda_available and self.state.real_mamba_executable
        if not self.args.skip_complexity and can_run_real_mamba:
            self.actions.append(
                BenchmarkAction(
                    name="complexity_strict_mamba",
                    command=[
                        py,
                        "scripts/benchmark_complexity.py",
                        "--batch-size",
                        batch,
                        "--max-seq-len",
                        max_seq,
                        "--warmup-iters",
                        "5",
                        "--measured-iters",
                        "20",
                        "--strict-mamba",
                    ],
                    purpose="Measure strict real Mamba vs Transformer runtime and peak CUDA memory.",
                    required_cuda=True,
                    required_mamba=True,
                    required_nvml=False,
                    max_retries=3,
                )
            )
        elif not self.args.skip_complexity:
            self.state.warnings.append("Complexity benchmark skipped because CUDA or real Mamba execution is unavailable.")

        if not self.args.skip_energy and can_run_real_mamba and self.state.nvml_available:
            self.actions.append(
                BenchmarkAction(
                    name="energy_strict_mamba",
                    command=[
                        py,
                        "scripts/benchmark_energy.py",
                        "--batch-size",
                        batch,
                        "--max-seq-len",
                        max_seq,
                        "--warmup-iters",
                        "5",
                        "--measured-iters",
                        "20",
                        "--strict-mamba",
                    ],
                    purpose="Measure strict real Mamba vs Transformer energy through NVML.",
                    required_cuda=True,
                    required_mamba=True,
                    required_nvml=True,
                    max_retries=2,
                )
            )
        elif not self.args.skip_energy:
            self.state.warnings.append("Energy benchmark skipped because CUDA, real Mamba execution, or NVML is unavailable.")
            append_unique(self.state.forbidden_claims, "Measured energy efficiency is unsupported because power measurements are unavailable.")

        return self.actions

    def execute_action(self, action: BenchmarkAction) -> ActionResult:
        commands = [action.command] + self.retry_with_smaller_config(action, "")
        last_result: Optional[ActionResult] = None
        for attempt_index, command in enumerate(commands[: action.max_retries + 1]):
            result = self._run_command(action, command, attempt_index)
            self.state.executed_actions.append(asdict(result))
            last_result = result
            if result.status == "ok":
                if result.generated_csv:
                    append_unique(self.state.generated_files, result.generated_csv)
                return result
            if result.failure_reason == "fallback_used":
                self.state.warnings.append(f"{action.name} invalid: fallback appeared in benchmark output.")
                break
            if result.failure_reason not in {"oom", "command_failed"}:
                break
        assert last_result is not None
        return last_result

    def _run_command(self, action: BenchmarkAction, command: List[str], attempt_index: int) -> ActionResult:
        log_stem = action.name if attempt_index == 0 else f"{action.name}_retry{attempt_index}"
        stdout_path = RUNNER_LOGS_DIR / f"{log_stem}_stdout.txt"
        stderr_path = RUNNER_LOGS_DIR / f"{log_stem}_stderr.txt"
        meta_path = RUNNER_LOGS_DIR / f"{log_stem}_meta.json"

        started_at = datetime.now(timezone.utc).isoformat()
        process = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        stdout_path.write_text(process.stdout, encoding="utf-8")
        stderr_path.write_text(process.stderr, encoding="utf-8")
        failure_reason = detect_failure_reason(process.stdout, process.stderr, process.returncode)
        status = "ok" if process.returncode == 0 and failure_reason == "" else "failed"
        if failure_reason == "fallback_used":
            status = "invalid_fallback"
        if failure_reason == "oom":
            status = "oom"
        generated_csv = generated_csv_for_action(action.name) if status == "ok" else ""
        result = ActionResult(
            action_name=action.name,
            command=command,
            return_code=process.returncode,
            stdout_path=str(stdout_path),
            stderr_path=str(stderr_path),
            status=status,
            failure_reason=failure_reason,
            generated_csv=generated_csv,
        )
        write_json(
            meta_path,
            {
                "action": asdict(action),
                "attempt_index": attempt_index,
                "started_at": started_at,
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "result": asdict(result),
            },
        )
        append_unique(self.state.generated_files, str(meta_path))
        if status != "ok":
            self.state.failures.append(f"{action.name} attempt {attempt_index} failed: {failure_reason or 'unknown'}")
        return result

    def retry_with_smaller_config(self, action: BenchmarkAction, failure_reason: str) -> List[List[str]]:
        py = sys.executable
        if "complexity" in action.name:
            return [
                [
                    py,
                    "scripts/benchmark_complexity.py",
                    "--batch-size",
                    "4",
                    "--max-seq-len",
                    str(min(self.args.max_seq_len, 1024)),
                    "--warmup-iters",
                    "5",
                    "--measured-iters",
                    "20",
                    "--strict-mamba",
                ],
                [
                    py,
                    "scripts/benchmark_complexity.py",
                    "--batch-size",
                    "2",
                    "--max-seq-len",
                    str(min(self.args.max_seq_len, 768)),
                    "--warmup-iters",
                    "5",
                    "--measured-iters",
                    "20",
                    "--strict-mamba",
                ],
                [
                    py,
                    "scripts/benchmark_complexity.py",
                    "--batch-size",
                    "1",
                    "--max-seq-len",
                    str(min(self.args.max_seq_len, 384)),
                    "--warmup-iters",
                    "3",
                    "--measured-iters",
                    "10",
                    "--strict-mamba",
                ],
            ]
        if "energy" in action.name:
            return [
                [
                    py,
                    "scripts/benchmark_energy.py",
                    "--batch-size",
                    "4",
                    "--max-seq-len",
                    str(min(self.args.max_seq_len, 1024)),
                    "--warmup-iters",
                    "5",
                    "--measured-iters",
                    "20",
                    "--strict-mamba",
                ],
                [
                    py,
                    "scripts/benchmark_energy.py",
                    "--batch-size",
                    "2",
                    "--max-seq-len",
                    str(min(self.args.max_seq_len, 768)),
                    "--warmup-iters",
                    "5",
                    "--measured-iters",
                    "20",
                    "--strict-mamba",
                ],
            ]
        return []

    def analyze_complexity_results(self) -> Dict[str, Any]:
        path = REPORTS_DIR / "complexity_benchmark.csv"
        rows = read_csv(path)
        if not rows:
            self.complexity_summary = {"available": False, "reason": "complexity_benchmark.csv not found or empty"}
            self.state.warnings.append("Complexity benchmark audit skipped because result CSV was not found.")
            return self.complexity_summary

        required_columns = [
            "model_name",
            "seq_len",
            "batch_size",
            "device",
            "runtime_ms",
            "peak_cuda_memory_mb",
            "uses_real_mamba",
            "status",
            "mamba_param_count",
            "transformer_param_count",
            "param_diff_abs",
            "param_diff_pct",
            "param_tolerance_pct",
            "parameter_audit_passed",
            "benchmark_valid_for_claims",
        ]
        missing = missing_columns(rows, required_columns)
        if missing:
            self.complexity_summary = {"available": False, "reason": "benchmark CSV schema incomplete", "missing_columns": missing}
            append_unique(self.state.forbidden_claims, "Benchmark validity claims are unsupported because complexity CSV metadata is incomplete.")
            return self.complexity_summary

        mamba_rows = [
            row
            for row in rows
            if row.get("model") == "Mamba"
            and bool_from_text(row.get("uses_real_mamba"))
            and row.get("status") == "ok"
            and bool_from_text(row.get("benchmark_valid_for_claims"))
            and bool_from_text(row.get("parameter_audit_passed"))
        ]
        transformer_rows = [
            row
            for row in rows
            if row.get("model") == "Transformer"
            and row.get("status") == "ok"
            and bool_from_text(row.get("benchmark_valid_for_claims"))
            and bool_from_text(row.get("parameter_audit_passed"))
        ]
        fallback_rows = [row for row in rows if row.get("model") == "MambaFallback" or row.get("status") in {"fallback_invalid_for_claims", "invalid_fallback"}]
        if fallback_rows:
            self.state.warnings.append("Fallback rows were detected; they are excluded from real Mamba claims.")
            append_unique(self.state.forbidden_claims, "Mamba benchmark claims cannot use fallback rows.")

        pair = self._longest_common_pair(mamba_rows, transformer_rows, "forward_time_mean_ms", "peak_cuda_memory_mb")
        if pair is None:
            self.complexity_summary = {"available": False, "reason": "no comparable real Mamba and Transformer rows"}
            append_unique(self.state.forbidden_claims, "Runtime and peak CUDA memory efficiency are unsupported without comparable real Mamba and Transformer rows.")
            return self.complexity_summary

        seq_len, batch_size, mamba_row, transformer_row = pair
        mamba_runtime = safe_float(mamba_row.get("forward_time_mean_ms"))
        transformer_runtime = safe_float(transformer_row.get("forward_time_mean_ms"))
        mamba_memory = safe_float(mamba_row.get("peak_cuda_memory_mb"))
        transformer_memory = safe_float(transformer_row.get("peak_cuda_memory_mb"))
        runtime_supported = mamba_runtime < transformer_runtime
        memory_supported = mamba_memory < transformer_memory
        runtime_speedup = transformer_runtime / mamba_runtime if mamba_runtime > 0 else math.nan
        memory_ratio = transformer_memory / mamba_memory if mamba_memory > 0 else math.nan

        if runtime_supported:
            append_unique(
                self.state.allowed_claims,
                "Mamba showed lower forward runtime than Transformer at the longest common sequence length.",
            )
        else:
            append_unique(self.state.forbidden_claims, "Mamba forward-runtime efficiency is not supported by the current complexity benchmark.")

        if memory_supported:
            append_unique(
                self.state.allowed_claims,
                "Mamba showed lower peak CUDA memory than Transformer at the longest common sequence length.",
            )
        else:
            append_unique(self.state.forbidden_claims, "Mamba peak CUDA memory claim is forbidden for this benchmark run.")
            self.state.warnings.append("Mamba used more peak CUDA memory than Transformer at the longest common sequence length.")

        append_unique(
            self.state.allowed_claims,
            "Mamba was evaluated as a linear-time sequence-processing alternative to Transformer self-attention.",
        )
        self.complexity_summary = {
            "available": True,
            "seq_len": seq_len,
            "batch_size": batch_size,
            "mamba_runtime_ms": mamba_runtime,
            "transformer_runtime_ms": transformer_runtime,
            "runtime_speedup_transformer_over_mamba": runtime_speedup,
            "runtime_efficiency_supported": runtime_supported,
            "mamba_peak_cuda_memory_mb": mamba_memory,
            "transformer_peak_cuda_memory_mb": transformer_memory,
            "memory_ratio_transformer_over_mamba": memory_ratio,
            "memory_efficiency_supported": memory_supported,
            "mamba_param_count": safe_int(mamba_row.get("mamba_param_count")),
            "transformer_param_count": safe_int(mamba_row.get("transformer_param_count")),
            "param_diff_abs": safe_int(mamba_row.get("param_diff_abs")),
            "param_diff_pct": safe_float(mamba_row.get("param_diff_pct")),
            "param_tolerance_pct": safe_float(mamba_row.get("param_tolerance_pct")),
            "parameter_audit_passed": bool_from_text(mamba_row.get("parameter_audit_passed")),
        }
        return self.complexity_summary

    def analyze_energy_results(self) -> Dict[str, Any]:
        path = REPORTS_DIR / "energy_benchmark.csv"
        rows = read_csv(path)
        if not rows:
            self.energy_summary = {"available": False, "reason": "energy_benchmark.csv not found or empty"}
            append_unique(self.state.forbidden_claims, "Measured energy efficiency is unsupported without energy benchmark results.")
            self.state.warnings.append("Energy benchmark audit skipped because result CSV was not found.")
            return self.energy_summary

        required_columns = [
            "model_name",
            "seq_len",
            "batch_size",
            "device",
            "runtime_ms",
            "peak_cuda_memory_mb",
            "energy_joules_per_forward",
            "uses_real_mamba",
            "status",
            "mamba_param_count",
            "transformer_param_count",
            "param_diff_abs",
            "param_diff_pct",
            "param_tolerance_pct",
            "parameter_audit_passed",
            "benchmark_valid_for_claims",
        ]
        missing = missing_columns(rows, required_columns)
        if missing:
            self.energy_summary = {"available": False, "reason": "benchmark CSV schema incomplete", "missing_columns": missing}
            append_unique(self.state.forbidden_claims, "Measured energy claim is unsupported because energy CSV metadata is incomplete.")
            return self.energy_summary

        mamba_rows = [
            row
            for row in rows
            if row.get("model") == "Mamba"
            and bool_from_text(row.get("uses_real_mamba"))
            and row.get("status") == "ok"
            and bool_from_text(row.get("benchmark_valid_for_claims"))
            and bool_from_text(row.get("parameter_audit_passed"))
        ]
        transformer_rows = [
            row
            for row in rows
            if row.get("model") == "Transformer"
            and row.get("status") == "ok"
            and bool_from_text(row.get("benchmark_valid_for_claims"))
            and bool_from_text(row.get("parameter_audit_passed"))
        ]
        pair = self._longest_common_pair(mamba_rows, transformer_rows, "energy_per_sample_joule", "energy_per_forward_joule")
        if pair is None:
            self.energy_summary = {"available": False, "reason": "no comparable real Mamba and Transformer energy rows"}
            append_unique(self.state.forbidden_claims, "Measured energy efficiency is unsupported without comparable real Mamba and Transformer energy rows.")
            return self.energy_summary

        seq_len, batch_size, mamba_row, transformer_row = pair
        mamba_sample = safe_float(mamba_row.get("energy_per_sample_joule"))
        transformer_sample = safe_float(transformer_row.get("energy_per_sample_joule"))
        mamba_forward = safe_float(mamba_row.get("energy_per_forward_joule"))
        transformer_forward = safe_float(transformer_row.get("energy_per_forward_joule"))
        energy_available = not any(math.isnan(value) for value in (mamba_sample, transformer_sample, mamba_forward, transformer_forward))
        energy_supported = bool(energy_available and mamba_sample < transformer_sample)

        if energy_supported:
            append_unique(
                self.state.allowed_claims,
                "Mamba showed lower measured energy per sample than Transformer at the longest common sequence length.",
            )
        else:
            append_unique(self.state.forbidden_claims, "Measured energy efficiency is not supported by the current energy benchmark.")
            if not energy_available:
                self.state.warnings.append("Energy efficiency unavailable because power measurement was not available.")

        self.energy_summary = {
            "available": energy_available,
            "seq_len": seq_len,
            "batch_size": batch_size,
            "mamba_energy_per_forward_joule": mamba_forward,
            "transformer_energy_per_forward_joule": transformer_forward,
            "mamba_energy_per_sample_joule": mamba_sample,
            "transformer_energy_per_sample_joule": transformer_sample,
            "energy_efficiency_supported": energy_supported,
        }
        return self.energy_summary

    def _longest_common_pair(
        self,
        mamba_rows: Sequence[Dict[str, str]],
        transformer_rows: Sequence[Dict[str, str]],
        required_metric: str,
        secondary_metric: str,
    ) -> Optional[Tuple[int, int, Dict[str, str], Dict[str, str]]]:
        mamba_by_key = {
            (safe_int(row.get("seq_len")), safe_int(row.get("batch_size"))): row
            for row in mamba_rows
            if not math.isnan(safe_float(row.get(required_metric))) and not math.isnan(safe_float(row.get(secondary_metric)))
        }
        transformer_by_key = {
            (safe_int(row.get("seq_len")), safe_int(row.get("batch_size"))): row
            for row in transformer_rows
            if not math.isnan(safe_float(row.get(required_metric))) and not math.isnan(safe_float(row.get(secondary_metric)))
        }
        common = sorted(set(mamba_by_key).intersection(transformer_by_key), key=lambda item: (item[0], item[1]))
        if not common:
            return None
        seq_len, batch_size = common[-1]
        return seq_len, batch_size, mamba_by_key[(seq_len, batch_size)], transformer_by_key[(seq_len, batch_size)]

    def audit_pareto_results(self) -> Dict[str, Any]:
        pareto_path = RESULTS_DIR / "pareto_lambda_ranking.csv"
        report_path = REPORTS_DIR / "full_sweep_report.md"
        rows = read_csv(pareto_path)
        report_text = report_path.read_text(encoding="utf-8") if report_path.exists() else ""

        if not rows and not report_text:
            self.state.warnings.append("Pareto audit skipped because lambda sweep summary files were not found.")
            self.pareto_summary = {"available": False}
            return self.pareto_summary

        report_declares_failure = "Auxiliary penalty satisfies the predefined Pareto condition: False" in report_text
        eligible = []
        for row in rows:
            if row.get("lambda_name") == "Baseline":
                continue
            mse_degradation = safe_float(row.get("relative_mse_degradation"))
            violation_improvement = safe_float(row.get("violation_improvement_vs_baseline"))
            failures = str(row.get("pareto_condition_failures", "")).strip().lower()
            if mse_degradation < 0.25 and violation_improvement > 0 and failures in {"", "none"}:
                eligible.append(row.get("lambda_name", "unknown"))

        passes = bool(eligible) and not report_declares_failure
        if not passes:
            append_unique(self.state.forbidden_claims, "Auxiliary penalty improvement is not supported by the predefined Pareto condition.")
            self.state.warnings.append("Auxiliary penalty did not satisfy the predefined Pareto condition.")
        self.pareto_summary = {
            "available": True,
            "eligible_lambdas_detected_from_csv": eligible,
            "report_declares_failure": report_declares_failure,
            "pareto_condition_passed": passes,
        }
        return self.pareto_summary

    def audit_threshold_leakage(self) -> Dict[str, Any]:
        raw_path = RESULTS_DIR / "full_lambda_sweep_raw.csv"
        rows = read_csv(raw_path)
        required_fields = {
            "threshold_selection_split",
            "test_threshold_source",
            "test_threshold_search_performed",
        }
        if not rows:
            self.state.warnings.append("Threshold leakage audit inconclusive: raw result CSV was not found.")
            self.threshold_summary = {"available": False}
            return self.threshold_summary
        missing = required_fields.difference(rows[0].keys())
        if missing:
            self.state.warnings.append("Threshold leakage audit inconclusive: required metadata fields not found.")
            self.threshold_summary = {"available": True, "passed": False, "missing_fields": sorted(missing)}
            return self.threshold_summary

        invalid_rows = []
        for index, row in enumerate(rows):
            split_ok = row.get("threshold_selection_split") == "calibration"
            source_ok = row.get("test_threshold_source") == "calibration"
            search_ok = str(row.get("test_threshold_search_performed")).strip().lower() == "false"
            if not (split_ok and source_ok and search_ok):
                invalid_rows.append(index)

        if invalid_rows:
            append_unique(self.state.forbidden_claims, "Classification performance claims are unsupported because threshold leakage metadata failed audit.")
            self.state.failures.append("Threshold leakage detected in result metadata.")
            passed = False
        else:
            passed = True
            append_unique(self.state.allowed_claims, "Held-out test metrics used a calibration-selected frozen threshold in available result metadata.")

        self.threshold_summary = {
            "available": True,
            "passed": passed,
            "invalid_row_count": len(invalid_rows),
            "threshold_selection_split": "calibration",
            "test_threshold_source": "calibration",
            "test_threshold_search_performed": False,
        }
        return self.threshold_summary

    def validate_claims(self) -> str:
        if self.state.real_mamba_executable:
            append_unique(self.state.allowed_claims, "Real Mamba was executed.")
        else:
            append_unique(self.state.forbidden_claims, "Real Mamba execution was not verified.")

        append_unique(self.state.forbidden_claims, "Unbounded cross-setting superiority over Transformer is unsupported.")
        append_unique(self.state.forbidden_claims, "Field-use readiness claims are unsupported.")
        append_unique(self.state.forbidden_claims, "Learning-control claims are outside the benchmark scope.")

        if not self.state.cuda_available:
            return "INVALID: CUDA unavailable."
        if not self.state.real_mamba_executable:
            return "INVALID: Mamba execution unavailable."
        if any(result.get("status") == "invalid_fallback" for result in self.state.executed_actions):
            return "INVALID: fallback rows used in final comparison."
        if self.complexity_summary.get("reason") == "benchmark CSV schema incomplete" or self.energy_summary.get("reason") == "benchmark CSV schema incomplete":
            return "INVALID: benchmark CSV schema incomplete."
        if self.complexity_summary.get("available") and not self.complexity_summary.get("parameter_audit_passed", True):
            return "INVALID: parameter counts not sufficiently equalized."
        if self.threshold_summary.get("available") and not self.threshold_summary.get("passed", True):
            return "INVALID: threshold leakage detected."

        runtime_supported = bool(self.complexity_summary.get("runtime_efficiency_supported"))
        memory_supported = bool(self.complexity_summary.get("memory_efficiency_supported"))
        energy_supported = bool(self.energy_summary.get("energy_efficiency_supported"))
        if runtime_supported and memory_supported and energy_supported:
            return "VALID: bounded runtime, memory, and measured-energy claims supported under the tested configuration."
        if runtime_supported and energy_supported:
            return "VALID: bounded runtime and measured-energy claims supported under the tested configuration."
        if runtime_supported and not memory_supported:
            return "PARTIAL: runtime supported, memory not supported."
        if runtime_supported:
            return "VALID: bounded runtime claim supported under the tested configuration."
        return "INVALID: benchmark evidence did not support runtime claim."

    def write_report(self, final_verdict: str, dry_run: bool = False) -> None:
        report_path = REPORTS_DIR / "automated_benchmark_audit.md"
        env_lines = [
            f"- PyTorch version: {self.state.torch_version}",
            f"- Device: {self.state.device}",
            f"- CUDA available: {self.state.cuda_available}",
            f"- GPU name: {self.state.gpu_name}",
            f"- Total VRAM MB: {self.state.total_vram_mb if not math.isnan(self.state.total_vram_mb) else 'unavailable'}",
            f"- mamba_ssm importable: {self.state.mamba_importable}",
            f"- real Mamba executable: {self.state.real_mamba_executable}",
            f"- NVML available: {self.state.nvml_available}",
            f"- NVML reason: {self.state.nvml_reason or 'none'}",
            f"- Benchmark scripts present: {self.state.benchmark_scripts_present}",
        ]
        actions = self.state.executed_actions if self.state.executed_actions else [asdict(action) for action in self.actions]
        text = f"""# Automated Benchmark Audit

## Runner Purpose

This benchmark runner validates evidence and does not modify the predictive model.

Dry run: {dry_run}

## Environment Inspection

{chr(10).join(env_lines)}

## Executed Actions

```json
{json.dumps(actions, indent=2)}
```

## Complexity Benchmark Audit

```json
{json.dumps(self.complexity_summary, indent=2)}
```

## Energy Benchmark Audit

```json
{json.dumps(self.energy_summary, indent=2)}
```

## Peak CUDA Memory Audit

{self._memory_audit_text()}

## Allowed Claims

{markdown_list(self.state.allowed_claims)}

## Forbidden Claims

{markdown_list(self.state.forbidden_claims)}

## Warnings

{markdown_list(self.state.warnings)}

## Final Verdict

{final_verdict}

## Limitations

- This runner audits benchmark artifacts and environment evidence; it does not train or modify the predictive model.
- Runtime, memory, and measured energy conclusions are hardware-specific.
- Fallback rows are smoke-test evidence only and must not be used as real Mamba evidence.
- Missing benchmark CSV files make the corresponding audit inconclusive.
"""
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(text, encoding="utf-8")
        append_unique(self.state.generated_files, str(report_path))

    def _memory_audit_text(self) -> str:
        if not self.complexity_summary.get("available"):
            return "Peak CUDA memory comparison unavailable."
        mamba_memory = self.complexity_summary.get("mamba_peak_cuda_memory_mb")
        transformer_memory = self.complexity_summary.get("transformer_peak_cuda_memory_mb")
        ratio = self.complexity_summary.get("memory_ratio_transformer_over_mamba")
        supported = self.complexity_summary.get("memory_efficiency_supported")
        if supported:
            headline = "Mamba used less peak CUDA memory than Transformer at the longest common sequence length."
        else:
            headline = "GPU memory efficiency NOT supported: Mamba used more peak CUDA memory than Transformer at the longest common sequence length."
        return (
            f"{headline}\n\n"
            f"- Mamba peak CUDA memory MB: {mamba_memory}\n"
            f"- Transformer peak CUDA memory MB: {transformer_memory}\n"
            f"- Memory ratio Transformer/Mamba: {ratio}"
        )

    def run(self) -> str:
        self.inspect_environment()
        planned = self.plan_actions()
        if self.args.dry_run:
            print("Dry run planned actions:")
            for action in planned:
                print(f"- {action.name}: {command_to_text(action.command)}")
            final_verdict = self.validate_claims()
            self.write_report(final_verdict, dry_run=True)
            print(f"Final verdict: {final_verdict}")
            print(f"Report: {REPORTS_DIR / 'automated_benchmark_audit.md'}")
            return final_verdict

        for action in planned:
            print(f"Running {action.name}: {command_to_text(action.command)}")
            result = self.execute_action(action)
            print(f"  status={result.status} reason={result.failure_reason or 'none'}")

        self.analyze_complexity_results()
        self.analyze_energy_results()
        final_verdict = self.validate_claims()
        self.write_report(final_verdict)
        print(f"Final verdict: {final_verdict}")
        print(f"Report: {REPORTS_DIR / 'automated_benchmark_audit.md'}")
        return final_verdict


def main() -> None:
    runner = BenchmarkRunner(parse_args())
    runner.run()


if __name__ == "__main__":
    main()


