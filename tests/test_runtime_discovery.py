# -*- coding: utf-8 -*-
"""Smoke tests for runtime plugin discovery integration."""

from importlib import metadata


def test_grdl_processor_entry_point_registered():
    """Package should expose a grdl.processors entry point."""
    entry_points = metadata.entry_points(group="grdl.processors")
    matches = [ep for ep in entry_points if ep.name == "sar_filtering"]
    assert matches, "Expected grdl.processors entry point 'sar_filtering'."


def test_processing_module_loads_and_exports_processors():
    """Entry-point target module should load and expose processor classes."""
    eps = metadata.entry_points(group="grdl.processors")
    ep = next(ep for ep in eps if ep.name == "sar_filtering")

    target = ep.load()
    processors = getattr(target, "processors", None)
    assert isinstance(processors, list)

    names = {cls.__name__ for cls in processors}
    assert "MulogFilter" in names
    assert "NLSARFilter" in names
