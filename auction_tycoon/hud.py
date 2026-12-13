"""Optional, capture-excluded auction overlay.

All state passed across threads is immutable.  Importing this module never
loads Qt or creates a window, which also makes the formatters usable in CI.
"""
from dataclasses import dataclass
from html import escape
import logging
import math
import sys
import threading

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class HudSnapshot:
    phase_label: str = ""
    prediction: int | float | None = None
    raw_prediction: int | float | None = None
    r2_used: bool = False
    low: int | float | None = None
    upper: int | float | None = None
    bid_cap: int | float | None = None
    cap_reason: str = ""
    cells: int | None = None
    z_count: int | None = None
    facts_count: int | None = None
    remaining_bids: int | None = None
    clue_budget_left: int | float | None = None
    status_hint: str = ""
    r2_prediction: int | None = None
    candidate_prediction: int | None = None
    evidence_level: str = ""


def format_hud_amount(value: int | float | None) -> str:
    """Format money compactly; unknown or invalid values are shown as a dash."""
    if value is None:
        return "—"
    try:
        amount = float(value)
        if not math.isfinite(amount):
            return "—"
        if abs(amount) >= 10000:
            return f"{amount / 10000:.1f}万"
        return f"{amount:,.0f}"
    except (TypeError, ValueError, OverflowError):
        return "—"


def format_hud_lines(snapshot: HudSnapshot) -> tuple[str, ...]:
    """Return the four display lines without touching Qt or native APIs."""
    count = lambda value: "—" if value is None else str(value)
    heading = f"信息{snapshot.evidence_level}" if snapshot.evidence_level else "拍卖大亨"
    title = f"{heading} · {snapshot.phase_label or '等待'}"
    title += f"  {count(snapshot.cells)}格 · {count(snapshot.z_count)}Z · {count(snapshot.facts_count)}线索"
    prediction = f"预测 {format_hud_amount(snapshot.prediction)}"
    if snapshot.candidate_prediction is not None:
        prediction += f"  试算 {format_hud_amount(snapshot.candidate_prediction)}"
    elif snapshot.r2_used:
        prediction += f"  原{format_hud_amount(snapshot.raw_prediction)} · R2"
    risk = f"保守 {format_hud_amount(snapshot.low)}"
    risk += f" ~ {format_hud_amount(snapshot.upper)}｜限价 {format_hud_amount(snapshot.bid_cap)}"
    if snapshot.cap_reason:
        risk += f" {snapshot.cap_reason}"
    if snapshot.remaining_bids is not None:
        action = f"终拍剩 {snapshot.remaining_bids} 次"
    elif snapshot.clue_budget_left is not None:
        action = f"线索余 {format_hud_amount(snapshot.clue_budget_left)}"
    else:
        action = "等待状态"
    if snapshot.status_hint:
        action += f"｜{snapshot.status_hint}"
    return title, prediction, risk, action


class NullHud:
    def update(self, snapshot, hwnd: int | None = None):
        pass

    def hide(self):
        pass

    def close(self):
        pass


def _native_api():
    """Create strictly typed Win32 bindings, or fail closed on unsupported hosts."""
    if sys.platform != "win32":
        raise OSError("capture-excluded HUD requires Windows")
    if sys.getwindowsversion().build < 19041:
        raise OSError("capture exclusion requires Windows 10 version 2004 or newer")
    import ctypes
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32", use_last_error=True)
    hwnd_t = wintypes.HWND
    long_ptr = ctypes.c_ssize_t
    get_long = getattr(user32, "GetWindowLongPtrW", None) or user32.GetWindowLongW
    set_long = getattr(user32, "SetWindowLongPtrW", None) or user32.SetWindowLongW
    get_long.argtypes = [hwnd_t, ctypes.c_int]
    get_long.restype = long_ptr
    set_long.argtypes = [hwnd_t, ctypes.c_int, long_ptr]
    set_long.restype = long_ptr
    user32.IsWindow.argtypes = [hwnd_t]
    user32.IsWindow.restype = wintypes.BOOL
    user32.IsIconic.argtypes = [hwnd_t]
    user32.IsIconic.restype = wintypes.BOOL
    user32.GetForegroundWindow.restype = hwnd_t
    user32.ClientToScreen.argtypes = [hwnd_t, ctypes.POINTER(wintypes.POINT)]
    user32.ClientToScreen.restype = wintypes.BOOL
    user32.SetWindowPos.argtypes = [hwnd_t, hwnd_t, ctypes.c_int, ctypes.c_int,
                                    ctypes.c_int, ctypes.c_int, wintypes.UINT]
    user32.SetWindowPos.restype = wintypes.BOOL
    user32.SetWindowDisplayAffinity.argtypes = [hwnd_t, wintypes.DWORD]
    user32.SetWindowDisplayAffinity.restype = wintypes.BOOL
    user32.GetWindowDisplayAffinity.argtypes = [hwnd_t, ctypes.POINTER(wintypes.DWORD)]
    user32.GetWindowDisplayAffinity.restype = wintypes.BOOL
    get_dpi = getattr(user32, "GetDpiForWindow", None)
    if get_dpi:
        get_dpi.argtypes = [hwnd_t]
        get_dpi.restype = wintypes.UINT

    def secure(handle):
        # WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW
        ctypes.set_last_error(0)
        old = get_long(handle, -20)
        if not old and ctypes.get_last_error():
            return False
        ctypes.set_last_error(0)
        previous = set_long(handle, -20, old | 0x00080000 | 0x20 | 0x08000000 | 0x80)
        if not previous and ctypes.get_last_error():
            return False
        styles = get_long(handle, -20)
        required = 0x00080000 | 0x20 | 0x08000000 | 0x80
        affinity = wintypes.DWORD()
        return ((styles & required) == required
                and bool(user32.SetWindowDisplayAffinity(handle, 0x11))
                and bool(user32.GetWindowDisplayAffinity(handle, ctypes.byref(affinity)))
                and affinity.value == 0x11)

    def position(overlay, game):
        if not game or not user32.IsWindow(game) or user32.IsIconic(game):
            return False
        if user32.GetForegroundWindow() != game:
            return False
        point = wintypes.POINT(0, 0)
        if not user32.ClientToScreen(game, ctypes.byref(point)):
            return False
        # Win32 positioning uses the game's physical client origin.  The native
        # per-window DPI provides the logical 16 px offset on mixed monitors.
        dpi = get_dpi(game) if get_dpi else 96
        offset = round(16 * (dpi or 96) / 96)
        return bool(user32.SetWindowPos(overlay, hwnd_t(-1), point.x + offset,
                                        point.y + offset, 0, 0,
                                        0x0001 | 0x0010 | 0x0200))
    return secure, position


def create_hud(show_hud: bool):
    """Create a thread-safe controller, or a no-op when the HUD is unavailable."""
    if not show_hud:
        return NullHud()
    try:
        from PySide6.QtCore import QObject, Qt, QTimer, Signal, Slot
        from PySide6.QtWidgets import QApplication, QLabel, QVBoxLayout, QWidget
        app = QApplication.instance()
        if not isinstance(app, QApplication):
            return NullHud()
        secure, position = _native_api()

        class Bridge(QObject):
            wake = Signal(object)

            def __init__(self):
                super().__init__()
                self.lock = threading.RLock()
                self.pending = False
                self.wanted = False
                self.closed = False
                self.snapshot = None
                self.game = None
                self.window = None
                self.labels = None
                self.timer = None
                self.rendered = None
                self.unavailable = False
                self.wake.connect(self.apply, Qt.ConnectionType.QueuedConnection)

            def queue(self):
                if not self.pending:
                    self.pending = True
                    self.wake.emit(self.snapshot)

            def update(self, snapshot, hwnd=None):
                try:
                    with self.lock:
                        if self.closed or self.unavailable:
                            return
                        if self.wanted and self.game == hwnd and self.snapshot == snapshot:
                            return
                        self.snapshot, self.game, self.wanted = snapshot, hwnd, True
                        self.queue()
                except Exception:
                    log.debug("HUD update failed", exc_info=True)

            def hide(self):
                try:
                    with self.lock:
                        if self.closed:
                            return
                        self.wanted = False
                        self.queue()
                except Exception:
                    log.debug("HUD hide failed", exc_info=True)

            def close(self):
                try:
                    with self.lock:
                        if self.closed:
                            return
                        self.closed, self.wanted = True, False
                        self.queue()
                except Exception:
                    log.debug("HUD close failed", exc_info=True)

            def build_window(self, translucent: bool):
                flags = (Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
                         | Qt.WindowType.Tool | Qt.WindowType.WindowDoesNotAcceptFocus
                         | Qt.WindowType.WindowTransparentForInput)
                window = QWidget(None, flags)
                if translucent:
                    window.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
                window.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
                window.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
                window.setObjectName("auctionHud")
                background = "rgba(22, 26, 34, 225)" if translucent else "rgb(22, 26, 34)"
                window.setStyleSheet(f"QWidget#auctionHud {{background: {background};"
                                     "border: 1px solid rgba(255,255,255,45); border-radius: 10px;}"
                                     "QLabel {color: #e8edf5; background: transparent; border: 0;}")
                if not translucent:
                    window.setWindowOpacity(0.92)
                layout = QVBoxLayout(window)
                layout.setContentsMargins(12, 9, 12, 9)
                layout.setSpacing(3)
                labels = [QLabel(window) for _ in range(4)]
                labels[3].setStyleSheet("color: #f1c878;")
                for label in labels:
                    label.setTextFormat(Qt.TextFormat.PlainText)
                    layout.addWidget(label)
                window.setFixedWidth(340)
                return window, labels

            def make_window(self):
                # A per-pixel alpha layered window rejects WDA_EXCLUDEFROMCAPTURE with
                # ERROR_INVALID_HANDLE, so fall back to an opaque panel before giving up.
                for translucent in (True, False):
                    window, labels = self.build_window(translucent)
                    if secure(int(window.winId())):
                        self.window, self.labels = window, labels
                        break
                    window.close()
                    window.deleteLater()
                    if translucent:
                        log.info("HUD capture exclusion unavailable on a translucent window, "
                                 "retrying with an opaque panel")
                else:
                    log.warning("HUD capture exclusion could not be verified, overlay disabled")
                    raise OSError("HUD capture exclusion could not be verified")
                self.timer = QTimer(self)
                self.timer.setInterval(150)
                self.timer.timeout.connect(self.check_position)

            @Slot(object)
            def apply(self, _queued_snapshot):
                try:
                    with self.lock:
                        self.pending = False
                        closed, wanted, snapshot = self.closed, self.wanted, self.snapshot
                    if closed or not wanted or self.unavailable:
                        if self.timer:
                            self.timer.stop()
                        if self.window:
                            self.window.hide()
                            if closed:
                                self.window.close()
                                self.window.deleteLater()
                                self.window = None
                        if closed:
                            self.deleteLater()
                        return
                    if not self.window:
                        self.setParent(app)
                        self.make_window()
                    if snapshot != self.rendered:
                        lines = format_hud_lines(snapshot)
                        for index in (0, 2, 3):
                            label = self.labels[index]
                            label.setText(label.fontMetrics().elidedText(lines[index], Qt.TextElideMode.ElideRight, 314))
                        primary, separator, raw = lines[1].partition("  原")
                        reading = f'<span style="color:white; font-size:18px; font-weight:bold">{escape(primary)}</span>'
                        if separator:
                            reading += f'&nbsp; <span style="color:#b5c4d7">原{escape(raw)}</span>'
                        self.labels[1].setTextFormat(Qt.TextFormat.RichText)
                        self.labels[1].setText(reading)
                        cap = snapshot.bid_cap
                        color = "#f1c878" if cap is not None and cap <= 0 else "#85dda8"
                        self.labels[2].setStyleSheet(f"color: {color};")
                        self.window.adjustSize()
                        self.rendered = snapshot
                    self.check_position()
                    if not self.timer.isActive():
                        self.timer.start()
                except Exception:
                    log.debug("HUD rendering failed", exc_info=True)
                    try:
                        if not self.window:
                            with self.lock:
                                self.unavailable = True
                        if self.window:
                            self.window.hide()
                    except Exception:
                        log.debug("HUD error recovery failed", exc_info=True)

            @Slot()
            def check_position(self):
                try:
                    with self.lock:
                        wanted, game = not self.closed and self.wanted, self.game
                    if not self.window:
                        return
                    handle = int(self.window.winId())
                    if wanted and position(handle, game):
                        if not self.window.isVisible():
                            if not secure(handle):
                                return
                            self.window.show()
                            # Qt can move a newly shown window; restore the physical position.
                            if not position(int(self.window.winId()), game):
                                self.window.hide()
                    else:
                        self.window.hide()
                except Exception:
                    log.debug("HUD position check failed", exc_info=True)
                    try:
                        if self.window:
                            self.window.hide()
                    except Exception:
                        log.debug("HUD error recovery failed", exc_info=True)

        bridge = Bridge()
        bridge.moveToThread(app.thread())
        return bridge
    except Exception:
        log.warning("HUD unavailable", exc_info=True)
        return NullHud()
