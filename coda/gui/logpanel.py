"""Panel showing the running step: progress bar, coloured log lines and the list of warnings."""
from __future__ import annotations

import html
import re

from qtpy.QtCore import Qt
from qtpy.QtWidgets import (QCheckBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QPlainTextEdit,
                            QProgressBar, QPushButton, QSplitter, QVBoxLayout, QWidget)

from ..log import format_duration

LINE_RE = re.compile(r"^(\d\d:\d\d:\d\d) (DEBUG|INFO|WARNING|ERROR|CRITICAL)\s+(.*)$")
LEVEL_COLORS = {"DEBUG": "#8a8a8a", "INFO": None, "WARNING": "#e0a000", "ERROR": "#ff5555",
                "CRITICAL": "#ff5555"}


def parse_line(text: str) -> tuple[str, str]:
    """``(level, message)`` of a log line; lines without a level (tracebacks...) are INFO."""
    m = LINE_RE.match(text)
    if m:
        return m.group(2), text
    return "INFO", text


class LogPanel(QWidget):
    def __init__(self, runner, parent=None):
        super().__init__(parent)
        self.runner = runner
        self.n_warnings = 0

        self.title = QLabel("No step running")
        self.title.setStyleSheet("font-weight: bold")
        self.bar = QProgressBar()
        self.bar.setTextVisible(True)
        self.detail = QLabel("")
        self.detail.setWordWrap(True)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.setToolTip("Stop after the current image (images already processed are kept)")
        self.kill_btn = QPushButton("Force stop")
        self.kill_btn.setToolTip("Kill the step now (the image being written may be left incomplete)")
        self.details_box = QCheckBox("Show details (DEBUG)")
        self.details_box.setToolTip("Also show the debugging messages of the next steps (like coda -v)")
        self.cancel_btn.clicked.connect(runner.cancel)
        self.kill_btn.clicked.connect(runner.force_stop)
        self.details_box.toggled.connect(lambda on: setattr(runner, "details", on))

        self.text = QPlainTextEdit()
        self.text.setReadOnly(True)
        self.text.setMaximumBlockCount(5000)
        self.text.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.warnings_label = QLabel("Warnings: none")
        self.warnings = QListWidget()
        self.warnings.setToolTip("Warnings and errors of the steps run in this session")
        self.warnings.itemClicked.connect(self._show_warning)

        buttons = QHBoxLayout()
        buttons.addWidget(self.cancel_btn)
        buttons.addWidget(self.kill_btn)
        buttons.addStretch(1)
        buttons.addWidget(self.details_box)
        clear = QPushButton("Clear")
        clear.clicked.connect(self.clear)
        buttons.addWidget(clear)

        warn_box = QWidget()
        wl = QVBoxLayout(warn_box)
        wl.setContentsMargins(0, 0, 0, 0)
        wl.addWidget(self.warnings_label)
        wl.addWidget(self.warnings)
        split = QSplitter(Qt.Orientation.Vertical)
        split.addWidget(self.text)
        split.addWidget(warn_box)
        split.setSizes([300, 100])

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.title)
        lay.addWidget(self.bar)
        lay.addWidget(self.detail)
        lay.addLayout(buttons)
        lay.addWidget(split, 1)

        runner.line.connect(self.add_line)
        runner.progress.connect(self.on_progress)
        runner.started.connect(self.on_started)
        runner.finished.connect(self.on_finished)
        self._set_running(False)

    # ------------------------------------------------------------------ lines
    def add_line(self, text: str) -> None:
        level, msg = parse_line(text)
        color = LEVEL_COLORS.get(level)
        escaped = html.escape(msg).replace(" ", "&nbsp;")
        style = f"color:{color};" + ("font-weight:bold;" if level in ("ERROR", "CRITICAL") else "")
        self.text.appendHtml(f'<span style="{style}">{escaped}</span>' if color else f"<span>{escaped}</span>")
        if level in ("WARNING", "ERROR", "CRITICAL"):
            item = QListWidgetItem(msg)
            item.setForeground(Qt.GlobalColor.red if level != "WARNING" else Qt.GlobalColor.darkYellow)
            self.warnings.addItem(item)
            self.n_warnings += 1
            self.warnings_label.setText(f"Warnings and errors: {self.n_warnings}")

    def _show_warning(self, item: QListWidgetItem) -> None:
        found = self.text.find(item.text())  # search forward, then from the top
        if not found:
            cursor = self.text.textCursor()
            cursor.movePosition(cursor.MoveOperation.Start)
            self.text.setTextCursor(cursor)
            self.text.find(item.text())

    def clear(self) -> None:
        self.text.clear()
        self.warnings.clear()
        self.n_warnings = 0
        self.warnings_label.setText("Warnings: none")

    # ------------------------------------------------------------------ progress
    def _set_running(self, running: bool) -> None:
        self.cancel_btn.setEnabled(running)
        self.kill_btn.setEnabled(running and self.runner._proc is not None)

    def on_started(self, description: str) -> None:
        self.title.setText(f"Running: {description}")
        self.bar.setRange(0, 0)  # busy until the first progress event
        self.detail.setText("")
        self._set_running(True)

    def on_progress(self, ev: dict) -> None:
        total = int(ev.get("total") or 0)
        if total <= 0:
            return
        self.bar.setRange(0, total)
        self.bar.setValue(int(ev.get("completed", 0)))
        self.bar.setFormat(f"{ev.get('what', '')}  {ev.get('completed', 0)}/{total}  (%p%)")
        parts = []
        if ev.get("current") and ev.get("event") not in ("finish",):
            parts.append(f"current: {ev['current']}")
        if ev.get("last"):
            parts.append(f"last: {ev['last']}")
        timing = f"elapsed {format_duration(ev.get('elapsed') or 0)}"
        if ev.get("left") is not None and ev.get("event") != "finish":
            timing += f", about {format_duration(ev['left'])} left"
        parts.append(timing)
        self.detail.setText("  |  ".join(parts))

    def on_finished(self, description: str, code: int) -> None:
        if code == 0:
            self.title.setText(f"Finished: {description}")
        elif code == 130:
            self.title.setText(f"Cancelled: {description}")
        else:
            self.title.setText(f"Failed: {description} (see the messages below)")
        if self.bar.maximum() == 0:
            self.bar.setRange(0, 1)
            self.bar.setValue(1 if code == 0 else 0)
            self.bar.setFormat("")
        self._set_running(False)
