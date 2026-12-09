"""Pool tiles: segment them in the top-down view and count the pips of each half.

Classic vision only: threshold + contours. Pool tiles must be apart from each other
(a few mm is enough); two touching tiles are not split and are ignored.
"""
from dataclasses import dataclass

import cv2
import numpy as np

import config

SIZE_TOL = 0.25                 # accepted size deviation of a tile (fraction of the nominal size)
EDGE_MARGIN = 0.04              # ignored side border of each half (fraction of its width)
BAR_MARGIN = 0.10               # ignored band next to the central bar (fraction of a half)
DARK_FRACTION = 0.55            # a pixel is dark if gray < this * ivory brightness (90th pct.)
PIP_AREA_MIN, PIP_AREA_MAX = 0.012, 0.15   # pip area relative to (half width)^2
PIP_ELONGATION_MAX = 2.5        # pips are round; the central bar is long
MAX_PIPS = 6


@dataclass
class Tile:
    center_px: tuple[float, float]   # center of the top face (at the bar), top-down view px
    angle_deg: float                 # long axis, from half A to half B (downward), [0, 180)
    box: np.ndarray                  # 4 corners of the blob (px of the view), for drawing
    values: tuple[int, int]          # (A, B): A = top half (closer to the robot)
    ok: bool                         # False if a half shows more than 6 pips (bad read)


def detect(pool_img: np.ndarray) -> list[Tile]:
    """Whole tiles in the top-down view of the pool."""
    k = config.WARP_PX_PER_MM
    short_mm, long_mm = config.DOMINO_SIZE_MM
    gray = cv2.GaussianBlur(cv2.cvtColor(pool_img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))  # fill pips/bar
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))   # remove noise
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    tiles = []
    for c in contours:
        rect = cv2.minAreaRect(c)
        short, long = sorted(v / k for v in rect[1])
        # the blob may include the visible side face of the tile: allow it to be longer
        if abs(short / short_mm - 1) > SIZE_TOL or not 1 - SIZE_TOL < long / long_mm < 1 + 2 * SIZE_TOL:
            continue
        box = cv2.boxPoints(rect)
        strip, axis, side, top = _strip(pool_img, box)
        bar = _find_bar(strip)
        half_len = round(long_mm * k / 2)
        m = round(half_len * BAR_MARGIN)
        upper = strip[max(bar - half_len, 0): bar - m]
        lower = strip[bar + m: bar + half_len]
        a, b = _count_pips(upper), _count_pips(lower)
        center = top + axis * bar
        tiles.append(Tile(
            center_px=(float(center[0]), float(center[1])),
            angle_deg=float(np.degrees(np.arctan2(axis[1], axis[0])) % 180.0),
            box=box,
            values=(min(a, MAX_PIPS), min(b, MAX_PIPS)),
            ok=a <= MAX_PIPS and b <= MAX_PIPS,
        ))
    return tiles


def straightened_crop(pool_img: np.ndarray, tile: Tile) -> np.ndarray:
    return _strip(pool_img, tile.box)[0]


def _strip(img: np.ndarray, box: np.ndarray):
    """Blob straightened with its long axis vertical (1 px = 1 px of the view).

    Returns (strip, axis, side, top): `axis` points downward (A on top), `top` is the
    view px of the strip's top-center, so view px = top + axis * row + side * (col - w / 2).
    """
    center = box.mean(axis=0)
    e1, e2 = box[1] - box[0], box[2] - box[1]
    if np.linalg.norm(e1) < np.linalg.norm(e2):
        e1, e2 = e2, e1
    length, width = np.linalg.norm(e1), np.linalg.norm(e2)
    axis = e1 / length
    if axis[1] < 0 or (axis[1] == 0 and axis[0] < 0):
        axis = -axis
    side = np.float64([-axis[1], axis[0]])
    h, w = int(round(length)), int(round(width))
    top = center - axis * length / 2
    src = np.float32([top - side * width / 2, top + side * width / 2,
                      top - side * width / 2 + axis * length])
    dst = np.float32([[0, 0], [w, 0], [0, h]])
    strip = cv2.warpAffine(img, cv2.getAffineTransform(src, dst), (w, h),
                           borderMode=cv2.BORDER_REPLICATE)
    return strip, axis, side, top


def _find_bar(strip: np.ndarray) -> int:
    """Row of the central bar: the darkest row (median) in the middle of the blob."""
    gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY).astype(np.float64)
    h, w = gray.shape
    rows = np.median(gray[:, w // 4: 3 * w // 4], axis=1)
    lo, hi = int(h * 0.3), int(h * 0.7)
    return lo + int(np.argmin(rows[lo:hi]))


def _count_pips(half: np.ndarray) -> int:
    """Dark round blobs in one half, ignoring a thin border."""
    gray = cv2.cvtColor(half, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    m = round(w * EDGE_MARGIN)
    inner = gray[:, m: w - m]
    dark = (inner < DARK_FRACTION * np.percentile(inner, 90)).astype(np.uint8)
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    count = 0
    for c in contours:
        if not PIP_AREA_MIN * w * w <= cv2.contourArea(c) <= PIP_AREA_MAX * w * w:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        if x == 0 or x + bw >= inner.shape[1]:     # touches the side: tile edge or shadow
            continue
        _, (a, b), _ = cv2.minAreaRect(c)
        if max(a, b) / max(min(a, b), 1.0) <= PIP_ELONGATION_MAX:
            count += 1
    return count
