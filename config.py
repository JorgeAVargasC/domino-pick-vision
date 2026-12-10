"""Project constants: everything measured by hand lives here.

Frames:
  - image: camera px (1920x1080).
  - robot: UR3e base in ROS ("world" = "base_link" on robot 206), mm here and meters in
    the output JSON. Everything is expressed in this frame.
  - table: the robot frame mirrored in x, (-x, y), so it looks like the camera image
    (x to the right, y downward). Internal only.
"""

# --- Camera ---
CAMERA_NAME = "HD USB Camera"            # searched by name on Windows; otherwise use --cam
CAMERA_RESOLUTION = (1920, 1080)
CAMERA_EXPOSURE = -3                     # None = automatic
CAMERA_GAIN = 48
CAMERA_CALIBRATION_FILE = "config/camera-1920x1080.yaml"   # K and D (ost.yaml format)
STALE_FRAMES = 5                         # old buffered frames discarded before each photo

# --- ArUco ---
ARUCO_DICT = "DICT_4X4_50"
ARUCO_SIZE_MM = 80.0
MIN_ARUCO_VISIBLE = 2
MAX_ARUCO_ERROR_MM = 5.0                 # warn above this (layout or lens calibration is off)

# Center of each ArUco in the robot frame (mm): fingertips touching the center of each marker,
# read with `pick_tile.py --where` and corrected for the tool tilt (robot 206, 2026-12-10).
# Marker 3 is out of reach and is not used.
ARUCO_ROBOT_MM = {
    0: (33.1, 149.3),
    1: (-501.8, 157.6),
    2: (35.3, 444.1),
}

# --- Tiles ---
DOMINO_SIZE_MM = (24.1, 48.5)            # (short, long)
DOMINO_THICKNESS_MM = 9.0

# Zones in the robot frame (mm): (x_min, y_min, x_max, y_max). Tiles are only looked for here.
POOL_ZONE_ROBOT_MM = (-480.0, 90.0, -30.0, 290.0)     # loose tiles, standing vertical
GAME_ZONE_ROBOT_MM = (-550.0, 290.0, 100.0, 380.0)  # the game row, tiles lying horizontal (y > 380 reaches the ArUco papers)
PLACE_GAP_MM = 10.0              # gap between the end tile and the new one (adjust on the robot)
# Farther to the right of the camera (more negative robot x) the robot lands less precisely:
# from PLACE_GAP_FROM_X_MM on, the gap grows PLACE_GAP_GROWTH_MM every 100 mm.
PLACE_GAP_FROM_X_MM = -200.0
PLACE_GAP_GROWTH_MM = 0.0      # 0 after the 2026-12-10 recalibration; raise if needed again
GAME_START_ROBOT_MM = (-160.0, 320.0)  # first tile when the row is empty: middle of the reachable span
# Distance from the robot base axis (mm) where it can grab and place with the tool down.
# Pool tiles outside are skipped (the next closest one with N is used); the same for places.
REACH_MIN_MM = 220.0
REACH_MAX_MM = 520.0
WARP_PX_PER_MM = 3.0                     # resolution of the top-down view of the pool

# --- Gripper (RG2): how much it can open without touching the neighbours ---
GRIPPER_OPEN_MM = 100.0          # fully open (RG2 maximum)
FINGER_PAD_MM = (10.0, 25.0)     # footprint of one fingertip: (along the closing direction, across)
GRIP_MARGIN_MM = 2.0             # extra free space wanted around the tile and each finger pad
CLEARANCE_PX_PER_MM = 1.5        # resolution of the view used to look for neighbours

# --- ROS (rosbridge) ---
ROSBRIDGE_PORT = 9090
REQUEST_TOPIC = "/domino/request"        # std_msgs/Int8: number 0-6
REPORT_TOPIC = "/domino/report"          # std_msgs/String: JSON answer
