# -*- coding: utf-8 -*-
"""
Backend-agnostic factory for SAR speckle filters.

Usage
-----
    >>> from grdl_sar_filtering import create_speckle_filter
    >>> f = create_speckle_filter("mulog", number_looks=3)
    >>> filtered = f.apply(covariance_image)

Available backend names
-----------------------
- ``"mulog"``  — MuLoG (requires ``mulog`` extra).
- ``"nlsar"``  — NL-SAR (requires manual build of nlsartoolbox; Linux only).

License
-------
MIT License
Copyright (c) 2024 geoint.org
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from grdl_sar_filtering.filters._base import SpeckleFilterBase

# Registry maps name -> (module_path, class_name) for lazy import.
# Lazy loading keeps the factory importable even when optional deps are absent.
_REGISTRY: dict[str, tuple[str, str]] = {
    "mulog": ("grdl_sar_filtering.filters.mulog", "MulogFilter"),
    "nlsar": ("grdl_sar_filtering.filters.nlsar", "NLSARFilter"),
}


def create_speckle_filter(name: str, **init_kwargs: Any) -> "SpeckleFilterBase":
    """Instantiate a speckle filter by backend name.

    Parameters
    ----------
    name:
        Backend identifier; one of ``"mulog"`` or ``"nlsar"``.
    **init_kwargs:
        Keyword arguments forwarded to the filter class ``__init__``.

    Returns
    -------
    SpeckleFilterBase
        Instantiated filter; call ``.apply(image)`` to run it.

    Raises
    ------
    ValueError
        If *name* is not in the registry.
    ImportError / RuntimeError
        If the required optional dependency is not installed.
    """
    if name not in _REGISTRY:
        available = ", ".join(f'"{k}"' for k in sorted(_REGISTRY))
        raise ValueError(
            f"Unknown speckle filter backend {name!r}. "
            f"Available backends: {available}."
        )
    module_path, class_name = _REGISTRY[name]
    import importlib
    module = importlib.import_module(module_path)
    cls = getattr(module, class_name)
    return cls(**init_kwargs)
