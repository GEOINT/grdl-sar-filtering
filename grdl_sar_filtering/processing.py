# -*- coding: utf-8 -*-
"""
GRDL processor discovery entry-point module.

The entry point ``grdl.processors`` in ``pyproject.toml`` points to this
module so that grdl-runtime and grdk can discover ``MulogFilter`` and
``NLSARFilter`` automatically at runtime without any manual registration.

All processors are imported lazily through their respective adapter modules;
import errors from missing optional dependencies (mulog, nlsartoolbox) are
caught here and logged as warnings so discovery does not break the host
runtime when a dependency is absent.

License
-------
MIT License
Copyright (c) 2024 geoint.org
"""

from __future__ import annotations

import logging

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Processor registration
# Each item is a (import-path, class-name) pair; failures are isolated.
# ---------------------------------------------------------------------------

_PROCESSORS: list[tuple[str, str]] = [
    ("grdl_sar_filtering.filters.mulog", "MulogFilter"),
    ("grdl_sar_filtering.filters.nlsar", "NLSARFilter"),
]

_registered: list = []


def _load_processors() -> list:
    """Attempt to import and return all registered processor classes."""
    import importlib

    loaded = []
    for module_path, class_name in _PROCESSORS:
        try:
            module = importlib.import_module(module_path)
            cls = getattr(module, class_name)
            loaded.append(cls)
            logger.debug("grdl-sar-filtering: registered processor %s", class_name)
        except ImportError as exc:
            logger.warning(
                "grdl-sar-filtering: skipping %s — optional dependency missing: %s",
                class_name, exc,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "grdl-sar-filtering: skipping %s — unexpected error: %s",
                class_name, exc,
            )
    return loaded


# Eagerly load when the entry-point module is imported by grdl-runtime/grdk.
_registered = _load_processors()

# grdl-runtime discovers processors via the ``processors`` attribute.
processors = _registered
