"""napari GUI for CODA (``coda gui [SAMPLE]``, or Plugins > CODA pipeline in napari).

Needs the ``gui`` extra: ``pip install -e ".[gui]"``.
"""
from __future__ import annotations


def launch(sample=None):
    """Open napari with the CODA panel docked on the right, on ``sample`` if given."""
    import napari

    from .panel import CodaPanel

    viewer = napari.Viewer(title="CODA")
    panel = CodaPanel(viewer, sample)
    viewer.window.add_dock_widget(panel, name="CODA", area="right")
    napari.run()
    return panel
