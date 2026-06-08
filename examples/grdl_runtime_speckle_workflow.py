# -*- coding: utf-8 -*-
"""
grdl-runtime workflow example for grdl-sar-filtering.

Demonstrates running MuLoG or NL-SAR through ``grdl_rt.Workflow`` in
**direct array mode** (no file reader needed).  The script builds a small
synthetic multi-channel SAR covariance field, wires a workflow step that
calls the selected speckle backend, and executes it via the runtime engine.

This is intended as a smoke/integration example showing that:
1. The plugin package is importable.
2. Backends can be instantiated through the package factory.
3. The filtering call runs inside a ``Workflow`` execution path.

Usage
-----
    conda run -n grdx python examples/grdl_runtime_speckle_workflow.py --backend mulog
    conda run -n grdx python examples/grdl_runtime_speckle_workflow.py --backend nlsar
    conda run -n grdx python examples/grdl_runtime_speckle_workflow.py --list-entry-points

Notes
-----
- ``mulog`` requires optional dependency installation.
- ``nlsar`` requires a compiled ``nlsartoolbox`` module (Linux-first).
- This example prints clear dependency guidance if a backend is unavailable.

License
-------
MIT License
Copyright (c) 2024 geoint.org
"""

from __future__ import annotations

import argparse
import importlib.metadata
from typing import Callable

import numpy as np

from grdl_rt import Workflow

from grdl_sar_filtering import create_speckle_filter


def _make_synthetic_covariance(m: int = 64, n: int = 64, d: int = 2) -> np.ndarray:
    """Create a simple Hermitian positive semi-definite covariance field.

    The generated data is deterministic and lightweight for quick smoke runs.
    """
    rng = np.random.default_rng(7)
    cov = np.zeros((m, n, d, d), dtype=np.complex64)
    for i in range(d):
        power = rng.exponential(scale=1.0 + i, size=(m, n)).astype(np.float32)
        cov[:, :, i, i] = power
    return cov


def _make_wishart_noise(
    m: int = 64,
    n: int = 64,
    d: int = 2,
    looks: int = 3,
    seed: int = 17,
) -> np.ndarray:
    """Create a homogeneous complex Wishart covariance field for NL-SAR stats."""
    rng = np.random.default_rng(seed)
    sigma = np.eye(d, dtype=np.complex64)
    chol = np.linalg.cholesky(sigma)
    noise = np.empty((m, n, d, d), dtype=np.complex64)

    for i in range(m):
        for j in range(n):
            samples = (
                rng.normal(size=(looks, d)) + 1j * rng.normal(size=(looks, d))
            ).astype(np.complex64) / np.sqrt(2.0)
            samples = samples @ chol.T
            cov = (samples.conj().T @ samples) / looks
            noise[i, j] = cov.astype(np.complex64)
    return noise


def _list_grdl_processor_entry_points() -> None:
    """Print registered grdl.processors entry points."""
    eps = importlib.metadata.entry_points(group="grdl.processors")
    print("Registered grdl.processors entry points:")
    for ep in sorted(eps, key=lambda e: e.name):
        print(f"  - {ep.name}: {ep.value}")


def _build_step(backend: str, number_looks: float) -> Callable[[np.ndarray], np.ndarray]:
    """Return a callable workflow step bound to the chosen backend."""
    filt = create_speckle_filter(backend, number_looks=number_looks)
    noise_image = None
    if backend == "nlsar":
        noise_image = _make_wishart_noise(looks=max(1, int(round(number_looks))))

    def _run_filter(arr: np.ndarray) -> np.ndarray:
        if noise_image is not None:
            return filt.apply(arr, noise_image=noise_image)
        return filt.apply(arr)

    return _run_filter


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a grdl-runtime workflow using grdl-sar-filtering backends.",
    )
    parser.add_argument(
        "--backend",
        choices=["mulog", "nlsar"],
        default="mulog",
        help="Speckle filtering backend.",
    )
    parser.add_argument(
        "--number-looks",
        type=float,
        default=3.0,
        help="Equivalent number of looks (Wishart shape parameter).",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=64,
        help="Synthetic image size M=N=size.",
    )
    parser.add_argument(
        "--list-entry-points",
        action="store_true",
        help="List registered grdl.processors entry points and continue.",
    )
    args = parser.parse_args()

    if args.list_entry_points:
        _list_grdl_processor_entry_points()

    image = _make_synthetic_covariance(m=args.size, n=args.size, d=2)
    print(f"Input shape: {image.shape}, dtype: {image.dtype}")

    try:
        step_fn = _build_step(args.backend, args.number_looks)
    except (ImportError, RuntimeError) as exc:
        print("Backend unavailable:")
        print(exc)
        return 2

    wf = (
        Workflow("SAR Speckle Filtering Demo", version="0.1.0", modalities=["SAR"])
        .step(step_fn, name=f"{args.backend}-filter")
    )

    try:
        wf_result = wf.execute(
            image,
            prefer_gpu=False,
            progress_callback=lambda frac: print(f"  Progress: {frac:.0%}"),
        )
    except (ImportError, RuntimeError) as exc:
        print("Workflow execution failed:")
        print(exc)
        return 2

    # grdl-runtime versions may return either a raw ndarray or WorkflowResult.
    result = getattr(wf_result, "result", wf_result)

    print(f"Output shape: {result.shape}, dtype: {result.dtype}")
    print(
        f"Mean amplitude in/out: {np.mean(np.abs(image)):.4f} -> "
        f"{np.mean(np.abs(result)):.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
