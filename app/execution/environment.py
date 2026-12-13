"""Portable execution-environment and accelerator capability detection.

The research engine is intentionally capability-driven: a device is selected only
when the installed backend can actually execute the requested model.
"""
from __future__ import annotations

import importlib.util
import os
import platform
import sys
from dataclasses import dataclass, asdict
from typing import Any


@dataclass(frozen=True)
class DeviceInfo:
    kind: str
    name: str
    available: bool
    index: int | None = None
    memory_bytes: int | None = None
    backend: str | None = None
    notes: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ExecutionEnvironment:
    """Detect CPU/GPU/TPU/NPU capabilities without assuming one platform."""

    def __init__(self) -> None:
        self.python = sys.version.split()[0]
        self.os = platform.system()
        self.machine = platform.machine()
        self.devices = self._detect_devices()

    @staticmethod
    def _module_available(name: str) -> bool:
        try:
            return importlib.util.find_spec(name) is not None
        except ModuleNotFoundError:
            return False

    def _detect_devices(self) -> list[DeviceInfo]:
        devices: list[DeviceInfo] = [
            DeviceInfo("cpu", platform.processor() or self.machine or "CPU", True)
        ]

        try:
            import torch  # type: ignore
        except Exception:
            torch = None

        if torch is not None:
            try:
                if torch.cuda.is_available():
                    for i in range(torch.cuda.device_count()):
                        name = torch.cuda.get_device_name(i)
                        mem = None
                        try:
                            mem = int(torch.cuda.get_device_properties(i).total_memory)
                        except Exception:
                            pass
                        devices.append(DeviceInfo("cuda", name, True, i, mem, "torch"))
            except Exception:
                pass

            try:
                mps_ok = bool(
                    hasattr(torch.backends, "mps")
                    and torch.backends.mps.is_available()
                )
                if mps_ok:
                    devices.append(DeviceInfo("mps", "Apple Metal Performance Shaders", True, backend="torch"))
            except Exception:
                pass

            # Intel/other XPU support when available through modern PyTorch builds.
            try:
                xpu = getattr(torch, "xpu", None)
                if xpu is not None and xpu.is_available():
                    for i in range(xpu.device_count()):
                        devices.append(DeviceInfo("xpu", xpu.get_device_name(i), True, i, backend="torch"))
            except Exception:
                pass

        if self._module_available("torch_xla") or self._module_available("torch_xla.core.xla_model"):
            devices.append(DeviceInfo("tpu", "Torch/XLA TPU", True, backend="torch_xla"))

        if self._module_available("torch_npu"):
            try:
                import torch_npu  # noqa: F401  # type: ignore
                devices.append(DeviceInfo("npu", "Ascend/torch_npu", True, backend="torch_npu"))
            except Exception:
                pass

        # Environment hints are useful in hosted runtimes even when a vendor
        # package is not importable from the current process.
        if os.environ.get("COLAB_GPU") and not any(d.kind in {"cuda", "tpu"} for d in devices):
            devices.append(DeviceInfo("cuda", "Colab GPU (runtime hint)", True, notes="Detected from COLAB_GPU"))
        if os.environ.get("KAGGLE_URL_BASE"):
            devices.append(DeviceInfo("environment", "Kaggle", True, notes="KAGGLE_URL_BASE detected"))

        return devices

    def available(self, kind: str) -> list[DeviceInfo]:
        return [d for d in self.devices if d.available and d.kind == kind]

    def preferred_torch_device(self) -> str:
        """Best default PyTorch device using a safe portability order."""
        try:
            import torch  # type: ignore
        except Exception:
            return "cpu"
        try:
            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
        try:
            if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
        except Exception:
            pass
        try:
            xpu = getattr(torch, "xpu", None)
            if xpu is not None and xpu.is_available():
                return "xpu"
        except Exception:
            pass
        if self.available("npu"):
            return "npu"
        if self.available("tpu"):
            return "tpu"
        return "cpu"

    def resolve_torch_device(self, requested: str = "auto") -> str:
        requested = (requested or "auto").lower()
        if requested != "auto":
            if requested == "cuda" and not self.available("cuda"):
                raise RuntimeError("CUDA requested but no CUDA backend is available")
            if requested == "mps" and not self.available("mps"):
                raise RuntimeError("MPS requested but no MPS backend is available")
            if requested == "xpu" and not self.available("xpu"):
                raise RuntimeError("XPU requested but no XPU backend is available")
            if requested == "cpu":
                return "cpu"
            if requested in {"tpu", "npu"}:
                # These require their own runtime integration; expose a clear
                # identifier so the model layer can make the compatibility decision.
                if not self.available(requested):
                    raise RuntimeError(f"{requested.upper()} requested but no backend is available")
                return requested
            return requested
        return self.preferred_torch_device()

    def summary(self) -> dict[str, Any]:
        return {
            "python": self.python,
            "os": self.os,
            "machine": self.machine,
            "devices": [d.to_dict() for d in self.devices],
            "preferred_torch_device": self.preferred_torch_device(),
        }
