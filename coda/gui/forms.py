"""Forms editing ``coda.toml`` settings, and the base class of the step tabs."""
from __future__ import annotations

from dataclasses import dataclass

from qtpy.QtCore import QLocale, Qt
from qtpy.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QLabel, QLineEdit,
                            QMessageBox, QPushButton, QScrollArea, QSpinBox, QVBoxLayout, QWidget)


@dataclass
class Field:
    section: str
    key: str
    label: str
    kind: str = "str"          # int, float, bool, str, ints, floats, strs, choice
    default: object = None
    tip: str = ""
    choices: tuple = ()
    minimum: float = 0
    maximum: float = 1e9


EMPTY_CHOICE = "auto"  # shown for an empty setting value, e.g. device = "" (GPU if available)


def _parse_list(text: str, cast):
    items = [t.strip() for t in text.replace(";", ",").split(",") if t.strip()]
    return [cast(t) for t in items]


class SettingsForm(QGroupBox):
    """Edits a few ``coda.toml`` settings; :meth:`save` writes the changed ones to the file."""

    def __init__(self, title: str, fields: list[Field], parent=None):
        super().__init__(title, parent)
        self.fields = fields
        self.widgets = {}
        lay = QFormLayout(self)
        for f in fields:
            w = self._make_widget(f)
            if f.tip:
                w.setToolTip(f.tip)
            self.widgets[(f.section, f.key)] = w
            lay.addRow(f.label, w)

    def _make_widget(self, f: Field):
        if f.kind == "int":
            w = QSpinBox()
            w.setRange(int(f.minimum), int(min(f.maximum, 2**31 - 1)))
        elif f.kind == "float":
            w = QDoubleSpinBox()
            w.setLocale(QLocale.c())  # "4.00", not "4,000" (reads like four thousand)
            w.setDecimals(2)
            w.setRange(float(f.minimum), float(f.maximum))
        elif f.kind == "bool":
            w = QCheckBox()
        elif f.kind == "choice":
            w = QComboBox()
            w.addItems([str(c) or EMPTY_CHOICE for c in f.choices])
        else:
            w = QLineEdit()
            if f.kind in ("ints", "floats", "strs"):
                w.setPlaceholderText("comma-separated values")
        return w

    def load(self, sample) -> None:
        """Show the values of ``sample``'s coda.toml (defaults for missing settings)."""
        for f in self.fields:
            value = sample.section(f.section).get(f.key, f.default) if sample else f.default
            w = self.widgets[(f.section, f.key)]
            if f.kind == "int":
                w.setValue(int(value or 0))
            elif f.kind == "float":
                w.setValue(float(value or 0))
            elif f.kind == "bool":
                w.setChecked(bool(value))
            elif f.kind == "choice":
                w.setCurrentText(str(value) or EMPTY_CHOICE)
            elif f.kind in ("ints", "floats", "strs"):
                w.setText(", ".join(str(v) for v in (value or [])))
            else:
                w.setText("" if value is None else str(value))

    def values(self) -> dict:
        """``{section: {key: value}}`` from the widgets (raises ValueError on a malformed list)."""
        out: dict = {}
        for f in self.fields:
            w = self.widgets[(f.section, f.key)]
            if f.kind == "int":
                v = int(w.value())
            elif f.kind == "float":
                v = float(w.value())
                v = int(v) if v.is_integer() else v  # keep "umpix = 1" as written in the template
            elif f.kind == "bool":
                v = bool(w.isChecked())
            elif f.kind == "choice":
                v = "" if w.currentText() == EMPTY_CHOICE else w.currentText()
            elif f.kind == "ints":
                v = _parse_list(w.text(), int)
            elif f.kind == "floats":
                v = [int(x) if float(x).is_integer() else float(x) for x in _parse_list(w.text(), float)]
            elif f.kind == "strs":
                v = _parse_list(w.text(), str)
            else:
                v = w.text().strip()
            out.setdefault(f.section, {})[f.key] = v
        return out

    def save(self, sample) -> bool:
        try:
            sample.update(self.values())
        except ValueError as e:
            QMessageBox.warning(self, "CODA", f"A setting is not valid: {e}")
            return False
        return True


class StepTab(QScrollArea):
    """Base of the tabs: a scrollable column of groups, with access to the main panel."""

    def __init__(self, panel, intro: str = ""):
        super().__init__()
        self.panel = panel
        self.setWidgetResizable(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner = QWidget()
        self.column = QVBoxLayout(inner)
        if intro:
            text = QLabel(intro)
            text.setWordWrap(True)
            self.column.addWidget(text)
        self.setWidget(inner)
        self.forms: list[SettingsForm] = []

    @property
    def viewer(self):
        return self.panel.viewer

    @property
    def sample(self):
        return self.panel.sample

    def add(self, widget):
        self.column.addWidget(widget)
        return widget

    def add_form(self, form: SettingsForm) -> SettingsForm:
        self.forms.append(form)
        save = QPushButton("Save settings")
        save.setToolTip("Write these settings to coda.toml")
        save.clicked.connect(lambda: self.save_forms())
        form.layout().addRow(save)
        return self.add(form)

    def save_forms(self) -> bool:
        if self.sample is None:
            return False
        ok = all(f.save(self.sample) for f in self.forms)
        if ok:
            self.panel.settings_changed()
        return ok

    def button(self, text: str, slot, tip: str = "") -> QPushButton:
        b = QPushButton(text)
        if tip:
            b.setToolTip(tip)
        b.clicked.connect(lambda: self.panel.guard(slot))
        return b

    def group(self, title: str, *widgets) -> QGroupBox:
        box = QGroupBox(title)
        lay = QVBoxLayout(box)
        for w in widgets:
            if isinstance(w, str):
                lab = QLabel(w)
                lab.setWordWrap(True)
                lay.addWidget(lab)
            else:
                lay.addWidget(w)
        return self.add(box)

    def finish_layout(self) -> None:
        self.column.addStretch(1)

    def new_view(self, keep=(), ndisplay: int = 2) -> None:
        """Close the layers of the previous view (see :func:`coda.gui.layers.clear_view`) before showing
        new ones; ``keep``: names of the layers the new view builds on."""
        from .layers import clear_view

        hidden = clear_view(self.viewer, keep)
        if hidden:
            self.panel.log_info("kept, hidden, because not saved: " + ", ".join(hidden)
                                + " (make it visible in the layer list to save it)")
        self.viewer.dims.ndisplay = ndisplay

    # called by the panel
    def on_sample(self, sample) -> None:
        for f in self.forms:
            f.load(sample)
        self.refresh()

    def refresh(self) -> None:
        """Update what the tab shows from the files on disk (after a step finished)."""
