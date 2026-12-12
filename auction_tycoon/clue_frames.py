"""Bounded local board clips around clue events. These frames never drive decisions."""

import base64
from collections import deque
from datetime import datetime

import cv2
import numpy as np

_MAX_WINDOWS = 32
_MAX_FRAMES = 8
_WINDOW_SECONDS = 2.5
_BOARD_PHASES = ('buy', 'clue', 'public', 'final')


def board_crop(rgb: np.ndarray) -> np.ndarray | None:
    """Return only the calibrated auction board from a client RGB frame."""
    if rgb.shape == (1080, 1920, 3) and rgb.dtype == np.uint8:
        return rgb[237:918, 267:1080]
    return None


class ClueFrameTrace:
    def __init__(self) -> None:
        self.windows: list[dict] = []
        self._before: deque = deque(maxlen=2)
        self._active: list[tuple[float, dict]] = []
        self._epoch: float | None = None
        self._last: tuple[str, int | None] | None = None

    def mark(self, kind: str, *, action_id: str | None = None, settlement_index: int | None = None) -> None:
        if not self._before or len(self.windows) >= _MAX_WINDOWS:
            return
        at, last_frame = self._before[-1]
        window = {
            'kind': kind, 'action_id': action_id, 'clue_settlement_index': settlement_index,
            'anchor_frame': last_frame['sequence'], 'frames': [frame for _, frame in self._before],
        }
        self.windows.append(window)
        self._active.append((at + _WINDOW_SECONDS, window))

    def observe(self, rgb: np.ndarray, captured_at: float, sequence: int, phase: str, round_no: int | None,
                *, outline_stable: bool, hud_origin_sequence: int | None,
                stable_outlines: tuple[tuple[tuple[int, int], ...], ...] = ()) -> None:
        if phase not in _BOARD_PHASES or (board := board_crop(rgb)) is None:
            return
        phase_key = phase, round_no
        if self._last is not None and phase_key != self._last:
            self.mark('public_transition' if phase == 'public' else 'phase_transition')
        self._last = phase_key
        self._active = [(until, window) for until, window in self._active
                        if captured_at <= until and len(window['frames']) < _MAX_FRAMES]
        if phase == 'final' and not self._active:
            return
        if self._epoch is None:
            self._epoch = captured_at
        # Keep only the calibrated board rectangle. The pixels remain local.
        crop = cv2.resize(board, (408, 340), interpolation=cv2.INTER_AREA)
        ok, image = cv2.imencode('.jpg', cv2.cvtColor(crop, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 72])
        if not ok:
            return
        frame = {
            'sequence': sequence, 'elapsed_ms': round((captured_at - self._epoch) * 1000),
            'at': datetime.now().strftime('%H:%M:%S.%f')[:-3], 'phase': phase, 'round_no': round_no,
            'outline_stable': outline_stable, 'hud_origin_sequence': hud_origin_sequence,
            'stable_outlines': stable_outlines,
            'board_jpeg': base64.b64encode(image).decode('ascii'),
        }
        for _, window in self._active:
            window['frames'].append(frame)
        self._before.append((captured_at, frame))
