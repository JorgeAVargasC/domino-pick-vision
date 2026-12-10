"""Geometry: lens + ArUco -> top-down view of the pool -> robot frame.

There is a single frame of reference: the **robot** (ROS "world" = "base_link" on the 206).
The ArUco markers are placed in that frame using the centers measured with the robot
(config.ARUCO_ROBOT_MM). To keep the image right-side up, the "table" frame is the robot
frame mirrored in x:

    table (mm) = (-x_robot, y_robot)   ->  x to the right and y downward, as the camera sees it

H maps undistorted px -> table mm (plane z = 0). The image is never undistorted as a whole
(the lens model folds at the corners): only points are undistorted, and the top-down view
is built point by point.
"""
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

import config

ROOT = Path(__file__).resolve().parent


class CalibrationError(Exception):
    """Missing ArUco markers or the image does not come from the calibrated camera."""


def _load_intrinsics(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """K (3x3) and D (k1, k2, p1, p2, k3) from an ost.yaml file."""
    text = path.read_text(encoding="utf-8")

    def matrix(name: str) -> np.ndarray:
        m = re.search(rf"^{name}:.*?data:\s*\[(.*?)\]", text, re.S | re.M)
        return np.float64([v for v in re.split(r"[,\s]+", m.group(1)) if v])

    return matrix("camera_matrix").reshape(3, 3), matrix("distortion_coefficients")


K, D = _load_intrinsics(ROOT / config.CAMERA_CALIBRATION_FILE)
_ARUCO = cv2.aruco.ArucoDetector(
    cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, config.ARUCO_DICT))
)
# Corners of a marker relative to its center, in OpenCV order (TL, TR, BR, BL), table frame
_SQUARE = np.float64([[-1, -1], [1, -1], [1, 1], [-1, 1]]) / 2 * config.ARUCO_SIZE_MM


def robot_to_table(xy) -> tuple[float, float]:
    return -float(xy[0]), float(xy[1])


def table_to_robot(xy) -> tuple[float, float]:
    return -float(xy[0]), float(xy[1])  # the mirror is its own inverse


def table_angle_to_robot(angle_rad: float) -> float:
    """Direction in the table -> direction in the robot (mirror in x)."""
    return float(np.arctan2(np.sin(angle_rad), -np.cos(angle_rad)))


def zone_table(zone_robot) -> tuple[float, float, float, float]:
    """A zone (x_min, y_min, x_max, y_max) in the robot frame -> (x0, y0, x1, y1) in the table."""
    x_min, y_min, x_max, y_max = zone_robot
    return -x_max, y_min, -x_min, y_max


@dataclass
class TableView:
    H: np.ndarray                  # undistorted px -> table mm (z = 0)
    camera_xy: np.ndarray          # camera position over the table (mm, table frame), approximate
    camera_height: float           # camera height over the table (mm), approximate
    error_mm: float                # RMS error of the ArUco corners
    markers: list[int]             # ArUco ids used


def locate_table(frame: np.ndarray) -> TableView:
    if (frame.shape[1], frame.shape[0]) != config.CAMERA_RESOLUTION:
        raise CalibrationError(
            f"Frame is {frame.shape[1]}x{frame.shape[0]}, expected {config.CAMERA_RESOLUTION}"
        )
    corners, ids, _ = _ARUCO.detectMarkers(frame)
    seen = {} if ids is None else {
        int(i): c.reshape(4, 2) for i, c in zip(ids.ravel(), corners)
        if int(i) in config.ARUCO_ROBOT_MM
    }
    if len(seen) < config.MIN_ARUCO_VISIBLE:
        raise CalibrationError(
            f"Only ArUco {sorted(seen)} visible, need {config.MIN_ARUCO_VISIBLE} of "
            f"{sorted(config.ARUCO_ROBOT_MM)}"
        )

    used = sorted(seen)
    obj = np.vstack([
        np.float64(robot_to_table(config.ARUCO_ROBOT_MM[i])) + _SQUARE for i in used
    ])
    img = np.vstack([seen[i] for i in used]).astype(np.float64)
    und = cv2.undistortPoints(img.reshape(-1, 1, 2), K, D, P=K)
    H, _ = cv2.findHomography(und, obj)
    fitted = cv2.perspectiveTransform(und, H).reshape(-1, 2)
    error = float(np.sqrt(np.mean(np.sum((fitted - obj) ** 2, axis=1))))

    # Camera position (only for the tile-height parallax correction, a few mm)
    _, rvec, tvec = cv2.solvePnP(np.c_[obj, np.zeros(len(obj))], img, K, D,
                                 flags=cv2.SOLVEPNP_IPPE)
    R, _ = cv2.Rodrigues(rvec)
    cam = -R.T @ tvec.ravel()      # table frame: z points into the table, the camera has z < 0
    return TableView(H, cam[:2], float(-cam[2]), error, used)


def warp_zone(frame: np.ndarray, view: TableView, zone_robot, k: float | None = None) -> np.ndarray:
    """Top-down view of a zone: pixel (u, v) = table (x0 + u / k, y0 + v / k)."""
    x0, y0, x1, y1 = zone_table(zone_robot)
    k = k or config.WARP_PX_PER_MM
    w, h = round((x1 - x0) * k), round((y1 - y0) * k)
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    mm = np.c_[x0 + u.ravel() / k, y0 + v.ravel() / k].reshape(-1, 1, 2)
    und = cv2.perspectiveTransform(mm, np.linalg.inv(view.H)).reshape(-1, 2)
    # undistorted px -> normalized rays -> original px (with the lens distortion)
    rays = np.c_[und, np.ones(len(und))] @ np.linalg.inv(K).T
    px, _ = cv2.projectPoints(rays, np.zeros(3), np.zeros(3), K, D)
    maps = px.reshape(h, w, 2).astype(np.float32)
    return cv2.remap(frame, maps[..., 0], maps[..., 1], cv2.INTER_LINEAR)


def zone_px_to_table(pt, view: TableView, zone_robot) -> tuple[float, float]:
    """Pixel of warp_zone (top face of a tile) -> table mm of the tile center.

    The warp is on the table plane; the top face is DOMINO_THICKNESS_MM higher, so it
    appears pushed away from the point below the camera. This undoes that shift.
    """
    x0, y0, _, _ = zone_table(zone_robot)
    k = config.WARP_PX_PER_MM
    p = np.float64([x0 + pt[0] / k, y0 + pt[1] / k])
    scale = 1.0 - config.DOMINO_THICKNESS_MM / view.camera_height
    x, y = view.camera_xy + (p - view.camera_xy) * scale
    return float(x), float(y)
