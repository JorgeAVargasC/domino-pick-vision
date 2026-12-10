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
EMPTY_GRAY = 120                # brighter than this = something on the table (it is ~50-60)


DOWN = (0.0, 1.0)               # axis hints for detect(): pool tiles stand vertical,
RIGHT = (1.0, 0.0)              # game tiles lie horizontal


@dataclass
class Tile:
    center_px: tuple[float, float]   # center of the top face (at the bar), top-down view px
    axis: tuple[float, float]        # unit long axis, from half A to half B (follows the hint)
    box: np.ndarray                  # 4 corners of the blob (px of the view), for drawing
    values: tuple[int, int]          # (A, B): A = first half along the hint (top / left)
    ok: bool                         # False if a half shows more than 6 pips (bad read)


def detect(view_img: np.ndarray, hint: tuple[float, float] = DOWN) -> list[Tile]:
    """Whole tiles in a top-down view. `hint` says which way half A -> half B points."""
    k = config.WARP_PX_PER_MM
    short_mm, long_mm = config.DOMINO_SIZE_MM
    gray = cv2.GaussianBlur(cv2.cvtColor(view_img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))  # fill pips/bar
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))   # remove noise
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    tiles = []
    for c in contours:
        for box in _tile_boxes(cv2.minAreaRect(c), mask):
            strip, axis, top = _strip(view_img, box, hint)
            bar = _find_bar(strip)
            half_len = round(long_mm * k / 2)
            m = round(half_len * BAR_MARGIN)
            upper = strip[max(bar - half_len, 0): bar - m]
            lower = strip[bar + m: bar + half_len]
            a, b = _count_pips(upper), _count_pips(lower)
            center = top + axis * bar
            tiles.append(Tile(
                center_px=(float(center[0]), float(center[1])),
                axis=(float(axis[0]), float(axis[1])),
                box=box,
                values=(min(a, MAX_PIPS), min(b, MAX_PIPS)),
                ok=a <= MAX_PIPS and b <= MAX_PIPS,
            ))
    return tiles


def bright_blobs(view_img: np.ndarray, min_area_mm2: float = 150.0) -> int:
    """How many bright blobs (tiles, paper...) bigger than min_area_mm2 a view has.

    Blobs touching the top edge are left out: in the game view that edge borders the pool,
    and a pool tile can stick in a little. Fixed threshold, not Otsu: on an empty, all-dark
    zone Otsu would split the noise.
    """
    k = config.WARP_PX_PER_MM
    gray = cv2.GaussianBlur(cv2.cvtColor(view_img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, _, stats, _ = cv2.connectedComponentsWithStats((gray > EMPTY_GRAY).astype(np.uint8))
    stats = stats[1:]
    big = stats[:, cv2.CC_STAT_AREA] / (k * k) > min_area_mm2
    off_top = stats[:, cv2.CC_STAT_TOP] > 0
    return int(np.sum(big & off_top))


def _tile_boxes(rect, mask: np.ndarray) -> list[np.ndarray]:
    """Corners of the tile(s) in a blob: one tile, or n tiles touching end to end (game row).

    A blob about n tiles long is cut in n equal parts along its long axis, and each part is
    fitted again on the mask, so tiles that touch slightly offset still get their own box.
    """
    k = config.WARP_PX_PER_MM
    short_mm, long_mm = config.DOMINO_SIZE_MM
    w, h = rect[1]
    short, long = sorted((w / k, h / k))
    n = max(1, round(long / long_mm))
    # the blob may include the visible side face of the tile: allow it to be longer
    if not 1 - SIZE_TOL < long / (n * long_mm) < 1 + 2 * SIZE_TOL / n:
        return []
    if n == 1:
        return [cv2.boxPoints(rect)] if abs(short / short_mm - 1) <= SIZE_TOL else []
    if short / short_mm > 1 + 2 * SIZE_TOL:          # wider than an offset row: not tiles
        return []

    box = cv2.boxPoints(rect)
    e1, e2 = box[1] - box[0], box[2] - box[1]
    if np.linalg.norm(e1) >= np.linalg.norm(e2):
        corner, axis, side = box[0], e1, e2          # box[0] -> box[1] along, -> box[3] across
    else:
        corner, axis, side = box[1], e2, -e1         # box[1] -> box[2] along, -> box[0] across
    boxes = []
    for i in range(n):
        part = np.int32([corner + axis * i / n, corner + axis * (i + 1) / n,
                         corner + axis * (i + 1) / n + side, corner + axis * i / n + side])
        region = np.zeros_like(mask)
        cv2.fillPoly(region, [part], 255)
        found, _ = cv2.findContours(cv2.bitwise_and(mask, region), cv2.RETR_EXTERNAL,
                                    cv2.CHAIN_APPROX_SIMPLE)
        if not found:
            continue
        sub = cv2.minAreaRect(max(found, key=cv2.contourArea))
        sub_short, sub_long = sorted(v / k for v in sub[1])
        if (abs(sub_short / short_mm - 1) <= SIZE_TOL
                and 1 - SIZE_TOL < sub_long / long_mm < 1 + 2 * SIZE_TOL):
            boxes.append(cv2.boxPoints(sub))
    return boxes


def straightened_crop(view_img: np.ndarray, tile: Tile) -> np.ndarray:
    return _strip(view_img, tile.box, tile.axis)[0]


def _strip(img: np.ndarray, box: np.ndarray, hint):
    """Blob straightened with its long axis vertical (1 px = 1 px of the view).

    Returns (strip, axis, top): `axis` points along `hint` (half A first), `top` is the
    view px of the strip's first end, so view px of row r (centered) = top + axis * r.
    """
    center = box.mean(axis=0)
    e1, e2 = box[1] - box[0], box[2] - box[1]
    if np.linalg.norm(e1) < np.linalg.norm(e2):
        e1, e2 = e2, e1
    length, width = np.linalg.norm(e1), np.linalg.norm(e2)
    axis = e1 / length
    if axis @ np.float64(hint) < 0:
        axis = -axis
    side = np.float64([-axis[1], axis[0]])
    h, w = int(round(length)), int(round(width))
    top = center - axis * length / 2
    src = np.float32([top - side * width / 2, top + side * width / 2,
                      top - side * width / 2 + axis * length])
    dst = np.float32([[0, 0], [w, 0], [0, h]])
    strip = cv2.warpAffine(img, cv2.getAffineTransform(src, dst), (w, h),
                           borderMode=cv2.BORDER_REPLICATE)
    return strip, axis, top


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
