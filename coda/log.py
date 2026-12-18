"""Logging for CODA, with coloured console messages and progress bars from ``rich``.

Every module logs to a child of the ``coda`` logger (``logging.getLogger(__name__)``).
Levels used:

* ``DEBUG``    internal details, to understand what the algorithm did (registration scores, chosen
               reference, timings of sub-steps, array sizes, ...).
* ``INFO``     advancement: steps, image ``k/n`` with elapsed time and estimated time left, results.
* ``WARNING``  something unusual the run survived but you should look at (poor registration score,
               skipped image, missing file, ...).
* ``ERROR``    a step could not finish.

The ``coda`` command line configures logging itself (``-v``, ``-q``, ``--log-file``).  From Python,
call :func:`setup_logging` once, otherwise only warnings and errors are shown.

Console: messages are coloured by level (:data:`LEVEL_STYLES`) and loops over images
(:class:`Progress`) show a ``rich`` progress bar instead of a "k/n" and a "done" line per image.
Those lines still go to the log file, which is plain text, and to the console with DEBUG. In a
Jupyter notebook the bar is shown as a notebook widget.
"""
from __future__ import annotations

import contextlib
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Callable

from rich.console import Console
from rich.logging import RichHandler
from rich.progress import BarColumn, MofNCompleteColumn, ProgressColumn, TaskProgressColumn, TextColumn
from rich.progress import Progress as _RichProgress
from rich.progress import TimeElapsedColumn
from rich.text import Text
from rich.theme import Theme

LOGGER_NAME = "coda"
FILE_FORMAT = "%(asctime)s %(levelname)-7s [%(name)s] %(message)s"

# console styles (rich style strings): the level name, and the whole message for DEBUG/WARNING/ERROR
LEVEL_STYLES = {
    logging.DEBUG: "bright_black",
    logging.INFO: "green",
    logging.WARNING: "yellow",
    logging.ERROR: "bold red",
    logging.CRITICAL: "bold white on red",
}
_MESSAGE_STYLED = (logging.DEBUG, logging.WARNING, logging.ERROR, logging.CRITICAL)

logging.getLogger(LOGGER_NAME).addHandler(logging.NullHandler())

# Progress events for other programs (the GUI): with CODA_PROGRESS_STDOUT set, every event is also
# written to stdout as PROGRESS_PREFIX + JSON. With CODA_CANCEL_FILE set, a step stops at the next
# image once that file exists (images already processed are kept).
PROGRESS_PREFIX = "@@coda-progress "
_listeners: list[Callable[[dict], None]] = []


class Cancelled(KeyboardInterrupt):
    """The user asked to stop the current step (raised between two images)."""


def add_progress_listener(fn: Callable[[dict], None]) -> None:
    """Call ``fn(event)`` on every progress event (``event["event"]`` is start/skip/done/finish)."""
    if fn not in _listeners:
        _listeners.append(fn)


def remove_progress_listener(fn: Callable[[dict], None]) -> None:
    if fn in _listeners:
        _listeners.remove(fn)


def _stdout_listener(event: dict) -> None:
    sys.__stdout__.write(PROGRESS_PREFIX + json.dumps(event) + "\n")
    sys.__stdout__.flush()


def _cancel_requested() -> bool:
    path = os.environ.get("CODA_CANCEL_FILE")
    return bool(path) and Path(path).exists()


def check_cancel(what: str = "step") -> None:
    """Raise :class:`Cancelled` if the user asked to stop (for long loops inside one image)."""
    if _cancel_requested():
        raise Cancelled(f"{what} cancelled")


_console: Console | None = None  # console of the current setup_logging
_bar_enabled = False
_bar_details = False  # also show the per-image lines on the console (DEBUG)
_active: "Progress | None" = None


def _theme() -> Theme:
    names = {logging.DEBUG: "debug", logging.INFO: "info", logging.WARNING: "warning",
             logging.ERROR: "error", logging.CRITICAL: "critical"}
    return Theme({f"logging.level.{names[k]}": v for k, v in LEVEL_STYLES.items()}
                 | {"log.time": "dim", "progress.description": "bold"})


class _ConsoleHandler(RichHandler):
    """RichHandler that colours the whole message for DEBUG/WARNING/ERROR and, while a progress
    bar is shown, leaves the per-image progress lines to the log file."""

    def emit(self, record):
        if _active is not None and _active.bar is not None and getattr(record, "progress_detail", False) \
                and not _bar_details:
            return
        super().emit(record)

    def render_message(self, record, message):
        text = super().render_message(record, message)
        if record.levelno in _MESSAGE_STYLED and self.console.color_system is not None:
            text.stylize(LEVEL_STYLES[record.levelno])
        return text


class _PlainStdoutHandler(logging.StreamHandler):
    """Plain-text console handler that follows ``sys.stdout`` (used when it is not a terminal)."""

    def __init__(self, level):
        super().__init__(sys.stdout)
        self.setLevel(level)

    @property
    def stream(self):
        return sys.stdout

    @stream.setter
    def stream(self, value):
        pass


def setup_logging(level: int | str = "INFO", log_file=None, progress_bar: bool | None = None,
                  color: bool | None = None) -> logging.Logger:
    """Send CODA's log messages to the console at ``level`` and, optionally, to ``log_file``.

    The log file always records everything down to DEBUG (it is appended to, so successive runs
    accumulate) as plain text. Calling this again replaces the handlers of a previous call.

    ``progress_bar``: show progress bars. Default: in a terminal or a notebook, when ``level``
    shows INFO messages (not with WARNING, i.e. ``-q``).
    ``color``: colour the console. Default: when the console supports it, unless the ``NO_COLOR``
    environment variable is set (``FORCE_COLOR`` forces it). True also forces terminal behaviour,
    and colours even with ``NO_COLOR`` set.
    """
    global _console, _bar_enabled, _bar_details
    if isinstance(level, str):
        level = logging.getLevelName(level.upper())
    teardown_logging()
    log = logging.getLogger(LOGGER_NAME)
    log.setLevel(logging.DEBUG)
    log.propagate = False

    kw = {}
    if color is True:  # asked for explicitly: wins over a NO_COLOR environment variable
        kw["force_terminal"] = True
        kw["no_color"] = False
    elif color is False:
        kw["color_system"] = None
    _console = Console(theme=_theme(), **kw)  # file=None: follows sys.stdout (redirections, pytest)
    if progress_bar is None:
        progress_bar = level <= logging.INFO and (_console.is_terminal or _console.is_jupyter)
    _bar_enabled = bool(progress_bar)
    _bar_details = level <= logging.DEBUG

    name = "[%(name)s] " if level <= logging.DEBUG else ""
    if _console.is_terminal or _console.is_jupyter:
        console = _ConsoleHandler(console=_console, level=level, show_path=False, markup=False,
                                  rich_tracebacks=True, tracebacks_show_locals=False,
                                  log_time_format="%H:%M:%S", omit_repeated_times=False)
        console.setFormatter(logging.Formatter(name + "%(message)s"))
    else:  # redirected to a file / pipe: plain, unwrapped lines that are easy to grep
        console = _PlainStdoutHandler(level)
        console.setFormatter(logging.Formatter(f"%(asctime)s %(levelname)-7s {name}%(message)s", datefmt="%H:%M:%S"))
    console._coda = True
    log.addHandler(console)

    if log_file:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter(FILE_FORMAT, datefmt="%Y-%m-%d %H:%M:%S"))
        fh._coda = True
        log.addHandler(fh)
    return log


def teardown_logging() -> None:
    """Stop a running progress bar, remove the handlers of :func:`setup_logging` (closing the log
    file) and restore the defaults."""
    global _console, _bar_enabled
    if _active is not None:
        _active.close()
    _bar_enabled = False
    _console = None
    log = logging.getLogger(LOGGER_NAME)
    for h in list(log.handlers):
        if getattr(h, "_coda", False):
            log.removeHandler(h)
            h.close()
    log.setLevel(logging.NOTSET)
    log.propagate = True


def format_duration(seconds: float) -> str:
    """``75`` -> ``'1m15s'``, ``3725`` -> ``'1h02m'``."""
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds}s"
    m, s = divmod(seconds, 60)
    if m < 60:
        return f"{m}m{s:02d}s"
    h, m = divmod(m, 60)
    return f"{h}h{m:02d}m"


class _TimeLeftColumn(ProgressColumn):
    """Time left from the images actually processed (rich's own estimate counts skipped ones)."""

    def render(self, task) -> Text:
        prog = task.fields.get("prog")
        left = prog.time_left() if prog is not None else None
        if left is None or task.finished:
            return Text("")
        return Text(f"~{format_duration(left)} left", style="progress.remaining")


class Progress:
    """Log ``k/n`` progress of a loop over images, with elapsed time and time left.

    >>> prog = Progress(log, len(imlist), "downsampling")
    >>> for f in imlist:
    ...     prog.start(f.name)          # INFO  downsampling 3/45: name
    ...     if done_before:
    ...         prog.skip(); continue   # INFO    already done
    ...     ...
    ...     prog.done()                 # INFO    done in 12s (elapsed 1m02s, about 8m40s left)
    >>> prog.finish()

    The time left is estimated from the items actually processed (skipped ones don't count).
    In a terminal the per-image lines are replaced by a progress bar (see the module docstring).
    """

    _DETAIL = {"progress_detail": True}

    def __init__(self, logger: logging.Logger, total: int, what: str, unit: str = "image(s)", quiet: bool = False):
        """``quiet``: no log line per item (for many short items, e.g. training iterations: the caller
        logs a summary now and then); the progress bar and the GUI progress are still updated."""
        global _active
        self.log, self.total, self.what = logger, int(total), what
        self.unit, self.quiet = unit, quiet
        self.k = 0
        self.t0 = time.time()
        self.t_item = self.t0
        self.n_done = 0
        self.t_done = 0.0
        self.n_skip = 0
        self.current = ""
        self.last_extra = ""
        self.bar = None
        self.log.info(f"{what}: {self.total} {unit}")
        if _active is not None:  # a previous loop stopped without finish()
            _active.close()
        _active = self
        if _bar_enabled and _console is not None and self.total > 0:
            self.bar = _RichProgress(
                TextColumn("[progress.description]{task.description}"),
                BarColumn(),
                MofNCompleteColumn(),
                TaskProgressColumn(),
                TimeElapsedColumn(),
                _TimeLeftColumn(),
                TextColumn("{task.fields[info]}", style="cyan"),
                console=_console, refresh_per_second=4,
            )
            self.task = self.bar.add_task(what, total=self.total, info="", prog=self)
            self.bar.start()
        self._emit("begin")

    def _emit(self, event: str) -> None:
        """Send a progress event to the listeners (and to stdout with CODA_PROGRESS_STDOUT)."""
        if self.quiet and event in ("start", "done", "skip"):  # many short items: at most 2 events a second
            now = time.time()
            if now - getattr(self, "_last_emit", 0.0) < 0.5:
                return
            self._last_emit = now
        targets = list(_listeners)
        if os.environ.get("CODA_PROGRESS_STDOUT"):
            targets.append(_stdout_listener)
        if not targets:
            return
        left = self.time_left()
        info = {"event": event, "what": self.what, "k": self.k, "total": self.total,
                "completed": self.n_done + self.n_skip, "skipped": self.n_skip, "current": self.current,
                "last": self.last_extra, "elapsed": round(time.time() - self.t0, 1),
                "left": None if left is None else round(left, 1)}
        for fn in targets:
            try:
                fn(info)
            except Exception:  # a broken listener must not stop the step
                pass

    def time_left(self, now: float | None = None) -> float | None:
        """Estimated seconds left, from the average time of the items processed so far."""
        if not self.n_done:
            return None
        now = time.time() if now is None else now
        remaining = self.total - self.n_done - self.n_skip
        in_progress = now - self.t_item if self.k > self.n_done + self.n_skip else 0.0
        return max(self.t_done / self.n_done * remaining - in_progress, 0.0)

    def _update(self, advance: int = 0) -> None:
        if self.bar is None:
            return
        info = self.current
        if self.last_extra:
            info = f"{info}  (last: {self.last_extra})" if info else f"last: {self.last_extra}"
        self.bar.update(self.task, advance=advance, info=info)

    def start(self, name: str = "") -> None:
        if _cancel_requested():
            self.close()
            raise Cancelled(f"{self.what} cancelled before {self.k + 1}/{self.total}")
        self.k += 1
        self.t_item = time.time()
        self.current = name
        if not self.quiet:
            self.log.info(f"{self.what} {self.k}/{self.total}" + (f": {name}" if name else ""), extra=self._DETAIL)
        self._update()
        self._emit("start")

    def skip(self, reason: str = "already done") -> None:
        self.n_skip += 1
        if not self.quiet:
            self.log.info(f"  {reason}", extra=self._DETAIL)
        self._update(advance=1)
        self._emit("skip")

    def done(self, extra: str = "") -> None:
        dt = time.time() - self.t_item
        self.n_done += 1
        self.t_done += dt
        self.last_extra = extra
        if self.quiet:
            self._update(advance=1)
            self._emit("done")
            return
        msg = f"  done in {format_duration(dt)}"
        if extra:
            msg += f", {extra}"
        msg += f" (elapsed {format_duration(time.time() - self.t0)}"
        left = self.time_left()
        if left is not None and self.n_done + self.n_skip < self.total:
            msg += f", about {format_duration(left)} left"
        self.log.info(msg + ")", extra=self._DETAIL)
        self._update(advance=1)
        self._emit("done")

    def close(self) -> None:
        """Stop the bar (left on screen at its last state)."""
        global _active
        if self.bar is not None:
            self.bar.stop()
            self.bar = None
        if _active is self:
            _active = None

    def finish(self) -> None:
        self.current = ""
        self._update()
        self.close()
        msg = f"{self.what}: finished {self.k}/{self.total} in {format_duration(time.time() - self.t0)}"
        if self.n_skip:
            msg += f" ({self.n_skip} already done)"
        self.log.info(msg)
        self._emit("finish")


@contextlib.contextmanager
def timed(logger: logging.Logger, what: str, level: int = logging.DEBUG):
    """Log how long the ``with`` block took: ``what: 3.2s``."""
    t0 = time.time()
    yield
    logger.log(level, f"{what}: {time.time() - t0:.1f}s")
