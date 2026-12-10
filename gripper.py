"""Room for the gripper: how wide the RG2 can open around a tile without touching anything.

Two ways to grab a tile:
  across: fingers on the long sides, closing across the tile (holds 24.1 mm), the steadier one;
  along:  fingers on the short ends, closing along the tile (holds 48.5 mm).
For each, the fingers sweep from the open width down to the tile, so the band they travel
through, on both sides, must be free of anything bright (another tile, paper).
"""
from dataclasses import dataclass

import cv2
import numpy as np

import config
import geometry
import tiles


@dataclass
class Grasp:
    kind: str           # "across" | "along"
    open_mm: float      # how wide to open (<= GRIPPER_OPEN_MM)


class Clearance:
    """Bright pixels of the whole table (pool + game), to look for neighbours."""

    def __init__(self, frame: np.ndarray, view: geometry.TableView) -> None:
        pool, game = config.POOL_ZONE_ROBOT_MM, config.GAME_ZONE_ROBOT_MM
        self.zone = (min(pool[0], game[0]), min(pool[1], game[1]),
                     max(pool[2], game[2]), max(pool[3], game[3]))
        self.k = config.CLEARANCE_PX_PER_MM
        img = geometry.warp_zone(frame, view, self.zone, self.k)
        gray = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        self.bright = gray > tiles.EMPTY_GRAY
        self.x0, self.y0, _, _ = geometry.zone_table(self.zone)

    def _px(self, pts_table: np.ndarray) -> np.ndarray:
        return np.int32(np.round((pts_table - [self.x0, self.y0]) * self.k))

    def grasps(self, center: np.ndarray, axis: np.ndarray, own_box_table: np.ndarray) -> list[Grasp]:
        """Possible grasps for a tile (table mm), best first. Empty if there is no room."""
        bright = self.bright.copy()
        # the tile itself (with its visible side face) is not an obstacle
        own = cv2.fillPoly(np.zeros(bright.shape, np.uint8), [self._px(own_box_table)], 1)
        own = cv2.dilate(own, np.ones((5, 5), np.uint8)).astype(bool)
        bright[own] = False

        short_mm, long_mm = config.DOMINO_SIZE_MM
        side = np.float64([-axis[1], axis[0]])
        found = []
        for kind, closing, half_tile in (("across", side, short_mm / 2), ("along", axis, long_mm / 2)):
            across_dir = axis if kind == "across" else side
            half_open = min(self._free(bright, center, closing, across_dir, half_tile, +1),
                            self._free(bright, center, closing, across_dir, half_tile, -1))
            opening = min(config.GRIPPER_OPEN_MM, 2 * half_open)
            if opening >= 2 * (half_tile + config.GRIP_MARGIN_MM):
                found.append(Grasp(kind, float(round(opening, 1))))
        return found

    def _free(self, bright, center, closing, across_dir, half_tile, sign) -> float:
        """Largest half opening on one side: the finger pad must not reach anything bright."""
        pad_along, pad_across = config.FINGER_PAD_MM
        limit = config.GRIPPER_OPEN_MM / 2 + pad_along
        h, w = bright.shape
        half_band = pad_across / 2 + config.GRIP_MARGIN_MM     # pad width plus a margin
        offsets = np.linspace(-half_band, half_band, 15)
        for d in np.arange(half_tile, limit + 0.5, 1.0):
            pts = center + sign * closing * d + np.outer(offsets, across_dir)
            px = self._px(pts)
            inside = (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)
            if np.any(bright[px[inside, 1], px[inside, 0]]):
                return d - pad_along - 1.0     # 1 mm of safety
        return config.GRIPPER_OPEN_MM / 2
