#!/usr/bin/env python3
"""
Environment Verification Script — Skin Cancer CDSS
===================================================

Phase 0: Comprehensive environment check.
Reports system information, hardware capabilities, dependency status,
repository structure integrity, and identifies blockers.

Usage:
    python scripts/check_env.py
"""

import importlib
import json
import os
import platform
import shutil
import struct
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# ==============================================================================
# Constants
# ==============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORT_DIR = PROJECT_ROOT / "experiments" / "logs"

REQUIRED_PACKAGES = {
    # Core ML
    "torch": {"min_version": "2.0.0", "critical": True},
    "torchvision": {"min_version": "0.15.0", "critical": True},
    "timm": {"min_version": "0.9.0", "critical": True},
    # Data
    "numpy": {"min_version": "1.22.0", "critical": True},
    "pandas": {"min_version": "1.5.0", "critical": True},
    "scikit-learn": {"import_name": "sklearn", "min_version": "1.2.0", "critical": True},
    "scipy": {"min_version": "1.10.0", "critical": True},
    # Image processing
    "Pillow": {"import_name": "PIL", "min_version": "9.0.0", "critical": True},
    "opencv-python": {"import_name": "cv2", "min_version": "4.7.0", "critical": True},
    "albumentations": {"min_version": "1.3.0", "critical": True},
    # Visualization
    "matplotlib": {"min_version": "3.6.0", "critical": True},
    "seaborn": {"min_version": "0.12.0", "critical": False},
    # API / Backend
    "fastapi": {"min_version": "0.100.0", "critical": True},
    "uvicorn": {"min_version": "0.20.0", "critical": True},
    "pydantic": {"min_version": "2.0.0", "critical": True},
    "python-multipart": {"import_name": "multipart", "min_version": None, "critical": True},
    # Utilities
    "tqdm": {"min_version": "4.60.0", "critical": True},
    "PyYAML": {"import_name": "yaml", "min_version": "6.0", "critical": True},
    "tensorboard": {"min_version": "2.10.0", "critical": False},
    # Testing
    "pytest": {"min_version": "7.0.0", "critical": True},
    # Kaggle for data download
    "kaggle": {"min_version": None, "critical": False},
}

OPTIONAL_PACKAGES = {
    "mamba-ssm": {"import_name": "mamba_ssm", "purpose": "Native Mamba SSM kernels (Swin-UMamba)"},
    "causal-conv1d": {"import_name": "causal_conv1d", "purpose": "Causal convolution for Mamba"},
    "einops": {"import_name": "einops", "purpose": "Tensor rearrangement operations"},
    "grad-cam": {"import_name": "pytorch_grad_cam", "purpose": "Grad-CAM implementation"},
}

REQUIRED_DIRS = [
    "configs",
    "data",
    "src/segmentation",
    "src/backbones",
    "src/fusion",
    "src/classification",
    "src/uncertainty",
    "src/xai",
    "src/evaluation",
    "api",
    "ui",
    "scripts",
    "tests/unit",
    "tests/integration",
    "tests/data",
    "experiments/configs",
    "experiments/logs",
    "experiments/checkpoints",
    "experiments/predictions",
    "experiments/figures",
    "docs",
]

REQUIRED_CONFIG_FILES = [
    "configs/data.yaml",
    "configs/model.yaml",
    "configs/classification.yaml",
    "configs/segmentation.yaml",
    "configs/experiments.yaml",
    "configs/hardware.yaml",
]


# ==============================================================================
# Utilities
# ==============================================================================

class EnvReport:
    """Structured environment report builder."""

    def __init__(self):
        self.sections: Dict[str, Dict[str, Any]] = {}
        self.blockers: List[str] = []
        self.warnings: List[str] = []
        self.info: List[str] = []

    def add_section(self, name: str, data: Dict[str, Any]) -> None:
        self.sections[name] = data

    def add_blocker(self, msg: str) -> None:
        self.blockers.append(msg)

    def add_warning(self, msg: str) -> None:
        self.warnings.append(msg)

    def add_info(self, msg: str) -> None:
        self.info.append(msg)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": datetime.now().isoformat(),
            "sections": self.sections,
            "blockers": self.blockers,
            "warnings": self.warnings,
            "info": self.info,
        }


def version_tuple(v: str) -> Tuple[int, ...]:
    """Parse version string to comparable tuple."""
    parts = []
    for p in v.split("+")[0].split("."):
        try:
            parts.append(int(p))
        except ValueError:
            parts.append(0)
    return tuple(parts)


def check_version(installed: str, minimum: str) -> bool:
    """Check if installed version meets minimum requirement."""
    try:
        return version_tuple(installed) >= version_tuple(minimum)
    except Exception:
        return False


# ==============================================================================
# Check Functions
# ==============================================================================

def check_system(report: EnvReport) -> None:
    """Check system-level information."""
    print("\n" + "=" * 60)
    print("  SYSTEM INFORMATION")
    print("=" * 60)

    data = {
        "os": platform.system(),
        "os_release": platform.release(),
        "os_version": platform.version(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "python_bits": struct.calcsize("P") * 8,
        "cwd": os.getcwd(),
        "project_root": str(PROJECT_ROOT),
    }

    # RAM
    try:
        import psutil
        mem = psutil.virtual_memory()
        data["total_ram_gb"] = round(mem.total / (1024 ** 3), 1)
        data["available_ram_gb"] = round(mem.available / (1024 ** 3), 1)
        data["ram_percent_used"] = mem.percent
    except ImportError:
        data["total_ram_gb"] = "unknown (psutil not available)"

    # Disk space
    try:
        usage = shutil.disk_usage(str(PROJECT_ROOT))
        data["disk_total_gb"] = round(usage.total / (1024 ** 3), 1)
        data["disk_free_gb"] = round(usage.free / (1024 ** 3), 1)
    except Exception:
        data["disk_free_gb"] = "unknown"

    report.add_section("system", data)

    for key, val in data.items():
        print(f"  {key:>25s}: {val}")

    # Check disk space
    if isinstance(data.get("disk_free_gb"), (int, float)):
        if data["disk_free_gb"] < 20:
            report.add_warning(f"Low disk space: {data['disk_free_gb']} GB free. "
                               "HAM10000 + segmentation datasets need ~15-20 GB.")
        if data["disk_free_gb"] < 5:
            report.add_blocker(f"Critically low disk space: {data['disk_free_gb']} GB free.")


def check_gpu(report: EnvReport) -> None:
    """Check GPU/CUDA availability."""
    print("\n" + "=" * 60)
    print("  GPU / CUDA INFORMATION")
    print("=" * 60)

    data = {
        "cuda_available": False,
        "gpu_count": 0,
        "gpus": [],
        "cuda_version": None,
        "cudnn_version": None,
    }

    try:
        import torch
        data["cuda_available"] = torch.cuda.is_available()
        data["pytorch_version"] = torch.__version__
        data["pytorch_cuda_version"] = getattr(torch.version, "cuda", None)

        if torch.cuda.is_available():
            data["gpu_count"] = torch.cuda.device_count()
            data["cuda_version"] = torch.version.cuda
            data["cudnn_version"] = str(torch.backends.cudnn.version()) if torch.backends.cudnn.is_available() else None
            data["cudnn_enabled"] = torch.backends.cudnn.enabled

            for i in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(i)
                gpu_info = {
                    "index": i,
                    "name": props.name,
                    "total_memory_gb": round(props.total_memory / (1024 ** 3), 1),
                    "major": props.major,
                    "minor": props.minor,
                    "multi_processor_count": props.multi_processor_count,
                }
                data["gpus"].append(gpu_info)
        else:
            # Check if CPU-only torch was installed
            if "+cpu" in torch.__version__:
                data["note"] = "CPU-only PyTorch build detected"
                report.add_warning(
                    "PyTorch is installed as CPU-only build (torch " + torch.__version__ + "). "
                    "GPU training will not be available. To use CUDA, install the CUDA-enabled "
                    "build: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121"
                )
            else:
                report.add_warning("CUDA is not available. Training will run on CPU (very slow).")

    except ImportError:
        report.add_blocker("PyTorch is not installed!")

    # Check nvidia-smi
    try:
        result = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            data["nvidia_smi_available"] = True
            # Extract driver version
            for line in result.stdout.split("\n"):
                if "Driver Version" in line:
                    data["nvidia_driver"] = line.strip()
                    break
        else:
            data["nvidia_smi_available"] = False
    except (FileNotFoundError, subprocess.TimeoutExpired):
        data["nvidia_smi_available"] = False

    report.add_section("gpu", data)

    for key, val in data.items():
        if key != "gpus":
            print(f"  {key:>25s}: {val}")
    for gpu in data.get("gpus", []):
        print(f"  {'GPU ' + str(gpu['index']):>25s}: {gpu['name']} ({gpu['total_memory_gb']} GB)")

    if not data["cuda_available"]:
        report.add_info(
            "No GPU detected. The project can still proceed with CPU-only development, "
            "testing, and forward-pass verification. Actual model training will require "
            "GPU access (local or cloud: Colab, Kaggle, etc.)."
        )


def check_packages(report: EnvReport) -> None:
    """Check required and optional package installation."""
    print("\n" + "=" * 60)
    print("  REQUIRED PACKAGES")
    print("=" * 60)

    pkg_data = {"installed": {}, "missing": {}, "outdated": {}}

    for pkg_name, spec in REQUIRED_PACKAGES.items():
        import_name = spec.get("import_name", pkg_name.replace("-", "_"))
        min_ver = spec.get("min_version")
        critical = spec.get("critical", True)

        try:
            mod = importlib.import_module(import_name)
            version = getattr(mod, "__version__", "unknown")
            status = "OK"
            if min_ver and version != "unknown" and not check_version(version, min_ver):
                status = f"OUTDATED (need >= {min_ver})"
                pkg_data["outdated"][pkg_name] = {
                    "installed": version,
                    "required": min_ver,
                }
                if critical:
                    report.add_warning(f"{pkg_name} {version} is below minimum {min_ver}")
            else:
                pkg_data["installed"][pkg_name] = version

            print(f"  {pkg_name:>25s}: {version:>15s}  [{status}]")

        except ImportError:
            status = "MISSING"
            pkg_data["missing"][pkg_name] = {
                "critical": critical,
                "min_version": min_ver,
            }
            if critical:
                report.add_blocker(f"Critical package missing: {pkg_name}")
            else:
                report.add_warning(f"Optional package missing: {pkg_name}")
            print(f"  {pkg_name:>25s}: {'NOT INSTALLED':>15s}  [{'CRITICAL' if critical else 'WARNING'}]")

    print("\n" + "-" * 60)
    print("  OPTIONAL / MAMBA-RELATED PACKAGES")
    print("-" * 60)

    opt_data = {}
    for pkg_name, spec in OPTIONAL_PACKAGES.items():
        import_name = spec.get("import_name", pkg_name.replace("-", "_"))
        purpose = spec.get("purpose", "")
        try:
            mod = importlib.import_module(import_name)
            version = getattr(mod, "__version__", "installed")
            opt_data[pkg_name] = {"status": "installed", "version": version}
            print(f"  {pkg_name:>25s}: {version:>15s}  [OK]")
        except ImportError:
            opt_data[pkg_name] = {"status": "not_installed", "purpose": purpose}
            print(f"  {pkg_name:>25s}: {'NOT INSTALLED':>15s}  [INFO: {purpose}]")

    report.add_section("packages", {
        "required": pkg_data,
        "optional": opt_data,
    })


def check_mamba_cuda(report: EnvReport) -> None:
    """Check Mamba/CUDA compiler availability."""
    print("\n" + "=" * 60)
    print("  MAMBA / CUDA COMPILER CHECK")
    print("=" * 60)

    data = {
        "mamba_ssm_available": False,
        "causal_conv1d_available": False,
        "native_mamba_ready": False,
        "fallback_required": True,
    }

    try:
        import mamba_ssm  # noqa: F401
        data["mamba_ssm_available"] = True
        print(f"  {'mamba-ssm':>25s}: AVAILABLE")
    except ImportError:
        print(f"  {'mamba-ssm':>25s}: NOT AVAILABLE")

    try:
        import causal_conv1d  # noqa: F401
        data["causal_conv1d_available"] = True
        print(f"  {'causal-conv1d':>25s}: AVAILABLE")
    except ImportError:
        print(f"  {'causal-conv1d':>25s}: NOT AVAILABLE")

    # Check CUDA compiler
    nvcc_available = False
    try:
        result = subprocess.run(["nvcc", "--version"], capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            nvcc_available = True
            data["nvcc_version"] = result.stdout.strip().split("\n")[-1]
            print(f"  {'nvcc (CUDA compiler)':>25s}: {data['nvcc_version']}")
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass

    if not nvcc_available:
        print(f"  {'nvcc (CUDA compiler)':>25s}: NOT FOUND")
        data["nvcc_available"] = False

    data["native_mamba_ready"] = data["mamba_ssm_available"] and data["causal_conv1d_available"]
    data["fallback_required"] = not data["native_mamba_ready"]

    if data["fallback_required"]:
        report.add_warning(
            "Native Mamba kernels not available. A pure-PyTorch fallback will be used for "
            "development/testing. Fallback experiments will be clearly labelled."
        )
        print("\n  -> Will use PyTorch fallback for Swin-UMamba development.")
    else:
        print("\n  -> Native Mamba kernels available!")

    report.add_section("mamba", data)


def check_repository(report: EnvReport) -> None:
    """Verify repository structure integrity."""
    print("\n" + "=" * 60)
    print("  REPOSITORY STRUCTURE")
    print("=" * 60)

    missing_dirs = []
    present_dirs = []

    for d in REQUIRED_DIRS:
        path = PROJECT_ROOT / d
        if path.is_dir():
            present_dirs.append(d)
            print(f"  {d:>40s}: [OK] EXISTS")
        else:
            missing_dirs.append(d)
            print(f"  {d:>40s}: [X] MISSING")
            report.add_blocker(f"Required directory missing: {d}")

    print("\n" + "-" * 60)
    print("  CONFIGURATION FILES")
    print("-" * 60)

    missing_configs = []
    for f in REQUIRED_CONFIG_FILES:
        path = PROJECT_ROOT / f
        if path.is_file():
            size = path.stat().st_size
            print(f"  {f:>40s}: [OK] EXISTS ({size} bytes)")
        else:
            missing_configs.append(f)
            print(f"  {f:>40s}: [X] MISSING")
            report.add_blocker(f"Required config file missing: {f}")

    report.add_section("repository", {
        "project_root": str(PROJECT_ROOT),
        "present_dirs": present_dirs,
        "missing_dirs": missing_dirs,
        "missing_configs": missing_configs,
    })


def check_datasets(report: EnvReport) -> None:
    """Check if datasets are available locally."""
    print("\n" + "=" * 60)
    print("  DATASET AVAILABILITY")
    print("=" * 60)

    # Check common locations
    dataset_root = PROJECT_ROOT / "datasets"
    data = {
        "dataset_root": str(dataset_root),
        "datasets_found": {},
        "datasets_missing": [],
    }

    datasets = {
        "ham10000": dataset_root / "ham10000",
        "isic2017": dataset_root / "isic2017",
        "isic2018": dataset_root / "isic2018",
        "ph2": dataset_root / "ph2",
    }

    for name, path in datasets.items():
        if path.exists():
            num_files = sum(1 for _ in path.rglob("*") if _.is_file())
            data["datasets_found"][name] = {
                "path": str(path),
                "num_files": num_files,
            }
            print(f"  {name:>15s}: FOUND ({num_files} files) at {path}")
        else:
            data["datasets_missing"].append(name)
            print(f"  {name:>15s}: NOT FOUND (expected at {path})")

    # Check Kaggle credentials
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    data["kaggle_credentials"] = kaggle_json.exists()
    print(f"\n  {'Kaggle API key':>15s}: {'FOUND' if data['kaggle_credentials'] else 'NOT FOUND'}")

    if not data["datasets_found"]:
        report.add_warning(
            "No datasets found locally. Datasets need to be downloaded before training. "
            "HAM10000 is available via Kaggle. ISIC datasets from the ISIC Archive."
        )

    report.add_section("datasets", data)


def check_torch_features(report: EnvReport) -> None:
    """Check PyTorch-specific capabilities."""
    print("\n" + "=" * 60)
    print("  PYTORCH CAPABILITIES")
    print("=" * 60)

    data = {}

    try:
        import torch

        data["version"] = torch.__version__
        data["debug"] = torch.version.debug
        data["cuda_available"] = torch.cuda.is_available()

        # Check AMP support
        data["amp_available"] = hasattr(torch.cuda, "amp") or hasattr(torch, "autocast")
        print(f"  {'AMP (Mixed Precision)':>25s}: {'Available' if data['amp_available'] else 'Not available'}")

        # Check compile support (torch 2.0+)
        data["compile_available"] = hasattr(torch, "compile")
        print(f"  {'torch.compile':>25s}: {'Available' if data['compile_available'] else 'Not available'}")

        # Basic tensor test
        try:
            x = torch.randn(2, 3, 224, 224)
            y = torch.nn.functional.conv2d(x, torch.randn(64, 3, 7, 7), padding=3)
            data["cpu_tensor_test"] = "PASSED"
            print(f"  {'CPU tensor test':>25s}: PASSED (output shape: {list(y.shape)})")
        except Exception as e:
            data["cpu_tensor_test"] = f"FAILED: {str(e)}"
            report.add_blocker(f"PyTorch CPU tensor test failed: {e}")
            print(f"  {'CPU tensor test':>25s}: FAILED ({e})")

        # Check backends
        data["mkl_available"] = torch.backends.mkl.is_available() if hasattr(torch.backends, 'mkl') else False
        data["mkldnn_available"] = torch.backends.mkldnn.is_available() if hasattr(torch.backends, 'mkldnn') else False
        print(f"  {'MKL backend':>25s}: {'Available' if data['mkl_available'] else 'Not available'}")

    except ImportError:
        data["error"] = "PyTorch not installed"

    report.add_section("pytorch", data)


def generate_install_commands(report: EnvReport) -> List[str]:
    """Generate pip install commands for missing packages."""
    commands = []
    pkg_data = report.sections.get("packages", {}).get("required", {})
    missing = pkg_data.get("missing", {})

    if missing:
        # Group critical and non-critical
        critical_pkgs = [p for p, s in missing.items() if s.get("critical")]
        optional_pkgs = [p for p, s in missing.items() if not s.get("critical")]

        if critical_pkgs:
            commands.append(f"pip install {' '.join(critical_pkgs)}")
        if optional_pkgs:
            commands.append(f"pip install {' '.join(optional_pkgs)}")

    # Check if CUDA PyTorch is needed
    gpu_data = report.sections.get("gpu", {})
    if not gpu_data.get("cuda_available") and "+cpu" in str(gpu_data.get("pytorch_version", "")):
        commands.insert(0,
            "pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121"
        )

    return commands


# ==============================================================================
# Main
# ==============================================================================

def main():
    """Run all environment checks and produce report."""
    print("=" * 60)
    print("  SKIN CANCER CDSS -- ENVIRONMENT VERIFICATION")
    print("  Phase 0: Environment & Workspace Check")
    print(f"  Timestamp: {datetime.now().isoformat()}")
    print("=" * 60)

    report = EnvReport()

    # Run all checks
    check_system(report)
    check_gpu(report)
    check_packages(report)
    check_mamba_cuda(report)
    check_torch_features(report)
    check_repository(report)
    check_datasets(report)

    # Generate install commands
    install_cmds = generate_install_commands(report)

    # === Summary ===
    print("\n" + "=" * 60)
    print("  ENVIRONMENT SUMMARY")
    print("=" * 60)

    if report.blockers:
        print(f"\n  [X] BLOCKERS ({len(report.blockers)}):")
        for b in report.blockers:
            print(f"     - {b}")

    if report.warnings:
        print(f"\n  [!] WARNINGS ({len(report.warnings)}):")
        for w in report.warnings:
            print(f"     - {w}")

    if report.info:
        print(f"\n  [i] INFO ({len(report.info)}):")
        for i in report.info:
            print(f"     - {i}")

    if install_cmds:
        print(f"\n  [PKG] RECOMMENDED INSTALL COMMANDS:")
        for cmd in install_cmds:
            print(f"     $ {cmd}")

    # Overall status
    has_critical_blockers = any(
        "Critical package missing" in b or "PyTorch" in b
        for b in report.blockers
    )

    print("\n" + "=" * 60)
    if has_critical_blockers:
        print("  STATUS: [X] BLOCKED -- Critical dependencies missing")
        print("  ACTION: Install missing packages before proceeding")
    elif report.blockers:
        print("  STATUS: [!] PARTIAL -- Some non-critical issues detected")
        print("  ACTION: Address blockers, then proceed to Phase 1")
    else:
        print("  STATUS: [OK] READY -- Environment verified")
        print("  ACTION: Proceed to Phase 1 (Dataset Infrastructure)")
    print("=" * 60)

    # Save report
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORT_DIR / "phase0_env_report.json"
    report_dict = report.to_dict()
    report_dict["install_commands"] = install_cmds
    report_dict["overall_status"] = "blocked" if has_critical_blockers else (
        "partial" if report.blockers else "ready"
    )

    with open(report_path, "w") as f:
        json.dump(report_dict, f, indent=2, default=str)

    print(f"\n  Report saved: {report_path}")

    return 0 if not has_critical_blockers else 1


if __name__ == "__main__":
    sys.exit(main())
