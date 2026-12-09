"""find_pick(frame, n): which pool tile to grab for number n, and where the robot must go.

CLI (no camera, no ROS):
    python pick.py --image assets/lab.jpg --number 4 [--debug out.png]
"""
import argparse
import json
import math

import cv2
import numpy as np

import geometry
import tiles


def _answer(n: int, message: str | None, **fields) -> dict:
    base = {"number": n, "found": False, "tile": None, "pick": None,
            "aruco_error_mm": None, "message": message}
    base.update(fields)
    return base


def find_pick(frame: np.ndarray, n: int, debug: dict | None = None) -> dict:
    """Answer for number n (0-6). The contract is described in README.md.

    If `debug` is a dict, it gets the pool view and the detected tiles (for drawing).
    """
    if not 0 <= n <= 6:
        return _answer(n, f"Invalid number {n} (must be 0-6)")
    try:
        view = geometry.locate_table(frame)
    except geometry.CalibrationError as e:
        return _answer(n, str(e))

    pool = geometry.warp_pool(frame, view)
    found = tiles.detect(pool)
    if debug is not None:
        debug.update(pool=pool, tiles=found)
    error = round(view.error_mm, 1)

    candidates = []
    for tile in found:
        if tile.ok and n in tile.values:
            x, y = geometry.table_to_robot(geometry.pool_px_to_table(tile.center_px, view))
            candidates.append((math.hypot(x, y), x, y, tile))
    if not candidates:
        text = (f"No tile with number {n} in the pool" if found
                else "No tiles detected in the pool")
        return _answer(n, text, aruco_error_mm=error)

    _, x, y, tile = min(candidates, key=lambda c: c[0])      # closest to the robot base
    yaw = geometry.table_angle_to_robot(math.radians(tile.angle_deg))
    yaw = (yaw + math.pi / 2) % math.pi - math.pi / 2         # a tile axis has no direction
    if debug is not None:
        debug["chosen"] = tile
    return _answer(
        n, None, found=True, tile=list(tile.values),
        pick={"x": round(x / 1000, 4), "y": round(y / 1000, 4), "yaw": round(yaw, 4)},
        aruco_error_mm=error,
    )


def draw(debug: dict) -> np.ndarray:
    """Pool view with every tile read (chosen one in green)."""
    img = debug["pool"].copy()
    for tile in debug["tiles"]:
        color = (0, 255, 0) if tile is debug.get("chosen") else (0, 140, 255)
        cv2.polylines(img, [np.int32(tile.box)], True, color, 2)
        x, y = np.int32(tile.box.min(axis=0))
        cv2.putText(img, f"{tile.values[0]}|{tile.values[1]}", (x, max(y - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return img


def main() -> None:
    parser = argparse.ArgumentParser(description="Pool tile to grab for a number (0-6)")
    parser.add_argument("--image", required=True)
    parser.add_argument("--number", type=int, required=True)
    parser.add_argument("--debug", help="save the pool view with the tiles read here")
    args = parser.parse_args()

    frame = cv2.imread(args.image)
    if frame is None:
        raise SystemExit(f"Cannot read {args.image}")
    debug = {} if args.debug else None
    print(json.dumps(find_pick(frame, args.number, debug), indent=2))
    if args.debug and "pool" in debug:
        cv2.imwrite(args.debug, draw(debug))


if __name__ == "__main__":
    main()
