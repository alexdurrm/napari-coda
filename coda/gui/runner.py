"""Running CODA steps from the GUI without freezing it.

* :meth:`StepRunner.run_command` runs ``coda <step> ...`` in a separate process. napari stays up
  whatever happens in the step (crash, out of memory), the step can be stopped, and its log lines
  and progress events come back through stdout.
* :meth:`StepRunner.run_task` runs a short Python function in a background thread (mosaic
  building, detection optimisation), with the same log lines and progress events.

One step runs at a time. :meth:`cancel` asks the step to stop before its next image (images already
processed are kept); :meth:`force_stop` kills the process.
"""
from __future__ import annotations

import json
import logging
import os
import sys
import tempfile
import time
import traceback
import uuid
from pathlib import Path

from qtpy.QtCore import QObject, QProcess, QProcessEnvironment, Signal

from ..log import PROGRESS_PREFIX, Cancelled, add_progress_listener, remove_progress_listener
from ..project import LOG_FILE

LINE_FORMAT = "%(asctime)s %(levelname)-7s %(message)s"
PACKAGE_ROOT = Path(__file__).resolve().parents[2]  # folder holding the ``coda`` package


class _QtLogHandler(logging.Handler):
    """Sends CODA log records of the GUI process to the runner (thread-safe through a Qt signal)."""

    def __init__(self, runner: "StepRunner"):
        super().__init__(logging.DEBUG)
        self.runner = runner
        self.setFormatter(logging.Formatter(LINE_FORMAT, datefmt="%H:%M:%S"))

    def emit(self, record):
        try:
            if record.levelno < logging.INFO and not self.runner.details:
                return
            self.runner.line.emit(self.format(record))
        except Exception:
            pass


class StepRunner(QObject):
    line = Signal(str)            # a log line "HH:MM:SS LEVEL   message"
    progress = Signal(dict)       # a progress event (see coda.log.Progress)
    started = Signal(str)         # description of the step
    finished = Signal(str, int)   # description, exit code (0 ok, 130 cancelled, other = error)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.details = False      # also show DEBUG lines (-v)
        self._proc: QProcess | None = None
        self._worker = None
        self._description = ""
        self._buffer = ""
        self._cancel_file = Path(tempfile.gettempdir()) / f"coda-cancel-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self._handler = _QtLogHandler(self)
        log = logging.getLogger("coda")
        log.addHandler(self._handler)
        if log.level == logging.NOTSET or log.level > logging.DEBUG:
            log.setLevel(logging.DEBUG)  # let INFO/DEBUG records reach the handler
        add_progress_listener(self._on_progress_event)

    def close(self) -> None:
        """Detach from logging and stop a running process (when the panel is closed)."""
        logging.getLogger("coda").removeHandler(self._handler)
        remove_progress_listener(self._on_progress_event)
        if self._proc is not None:
            self._proc.kill()
            self._proc.waitForFinished(3000)

    # ------------------------------------------------------------------ state
    @property
    def busy(self) -> bool:
        return self._proc is not None or self._worker is not None

    @property
    def description(self) -> str:
        return self._description

    def _begin(self, description: str) -> None:
        if self.busy:
            raise RuntimeError(f"'{self._description}' is still running")
        self._description = description
        self._cancel_file.unlink(missing_ok=True)
        self.started.emit(description)

    def cancel(self) -> None:
        """Ask the running step to stop before its next image."""
        if self.busy:
            self._cancel_file.touch()
            self.line.emit(time.strftime("%H:%M:%S") + " WARNING cancel requested: the step stops "
                           "after the current image")

    def force_stop(self) -> None:
        """Kill the running process now (the image being written may be left incomplete)."""
        if self._proc is not None:
            self.line.emit(time.strftime("%H:%M:%S") + " WARNING process killed; if an image was being "
                           "written, delete it before running the step again")
            self._proc.kill()

    # ------------------------------------------------------------------ separate process
    def command(self, args: list[str]) -> list[str]:
        """Full command line run for ``coda`` arguments."""
        extra = ["--no-color", "--no-progress-bar"] + (["-v"] if self.details else [])
        return [sys.executable, "-m", "coda", *[str(a) for a in args], *extra]

    def run_command(self, args: list[str], cwd, description: str) -> None:
        """Run ``coda <args>`` in a separate process."""
        self._begin(description)
        self._buffer = ""
        proc = QProcess(self)
        proc.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("CODA_PROGRESS_STDOUT", "1")
        env.insert("CODA_CANCEL_FILE", str(self._cancel_file))
        env.insert("PYTHONUNBUFFERED", "1")
        env.insert("PYTHONIOENCODING", "utf-8")
        old = env.value("PYTHONPATH", "")
        env.insert("PYTHONPATH", str(PACKAGE_ROOT) + (os.pathsep + old if old else ""))
        proc.setProcessEnvironment(env)
        proc.setWorkingDirectory(str(cwd))
        proc.readyReadStandardOutput.connect(self._read_output)
        proc.finished.connect(self._process_finished)
        proc.errorOccurred.connect(self._process_error)
        self._proc = proc
        cmd = self.command(args)
        self.line.emit(time.strftime("%H:%M:%S") + " INFO    $ coda " + " ".join(
            f'"{a}"' if " " in str(a) else str(a) for a in cmd[3:]))
        proc.start(cmd[0], cmd[1:])

    def _read_output(self) -> None:
        if self._proc is None:
            return
        self._buffer += bytes(self._proc.readAllStandardOutput()).decode("utf-8", "replace")
        *lines, self._buffer = self._buffer.split("\n")
        for raw in lines:
            self._handle_line(raw.rstrip("\r"))

    def _handle_line(self, text: str) -> None:
        if text.startswith(PROGRESS_PREFIX):
            try:
                self.progress.emit(json.loads(text[len(PROGRESS_PREFIX):]))
            except ValueError:
                pass
        elif text.strip():
            self.line.emit(text)

    def _process_error(self, error) -> None:
        if error == QProcess.ProcessError.FailedToStart and self._proc is not None:
            self.line.emit(time.strftime("%H:%M:%S") + f" ERROR   could not start {sys.executable}")
            self._finish(-1)

    def _process_finished(self, code, status=None) -> None:
        self._read_output()
        if self._buffer:
            self._handle_line(self._buffer)
            self._buffer = ""
        if status == QProcess.ExitStatus.CrashExit and code == 0:
            code = -1
        self._finish(int(code))

    def _finish(self, code: int) -> None:
        if self._proc is not None:
            self._proc.deleteLater()
        self._proc = None
        self._worker = None
        self._cancel_file.unlink(missing_ok=True)
        description, self._description = self._description, ""
        self.finished.emit(description, code)

    # ------------------------------------------------------------------ background thread
    def run_task(self, fn, args=(), description: str = "", log_folder=None, on_result=None) -> None:
        """Run ``fn(*args)`` in a background thread; ``on_result(value)`` is called (in the GUI
        thread) with its return value when it succeeds.

        ``log_folder``: also append the task's log to ``log_folder/coda.log``, like the CLI steps.
        """
        from napari.qt.threading import create_worker

        self._begin(description)
        file_handler = None
        if log_folder is not None:
            file_handler = logging.FileHandler(Path(log_folder) / LOG_FILE, encoding="utf-8")
            file_handler.setLevel(logging.DEBUG)
            file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-7s [%(name)s] %(message)s",
                                                        datefmt="%Y-%m-%d %H:%M:%S"))
            logging.getLogger("coda").addHandler(file_handler)
        cancel_file = str(self._cancel_file)
        log = logging.getLogger("coda.gui")

        def job():
            os.environ["CODA_CANCEL_FILE"] = cancel_file
            try:
                log.info(f"== {description}")
                out = fn(*args)
                return 0, out
            except Cancelled:
                log.warning("cancelled: images already processed are kept; run the step again to resume")
                return 130, None
            except Exception as e:
                log.error(f"{description} failed: {type(e).__name__}: {e}")
                log.debug("traceback:\n" + traceback.format_exc())
                return 1, None
            finally:
                os.environ.pop("CODA_CANCEL_FILE", None)

        worker = create_worker(job, _start_thread=False)

        def done(value):
            code, out = value
            if file_handler is not None:
                logging.getLogger("coda").removeHandler(file_handler)
                file_handler.close()
            self._finish(code)
            if code == 0 and on_result is not None:
                on_result(out)

        worker.returned.connect(done)
        self._worker = worker
        worker.start()

    def _on_progress_event(self, event: dict) -> None:
        # events of the GUI process itself (run_task); subprocess events arrive through stdout
        self.progress.emit(event)
