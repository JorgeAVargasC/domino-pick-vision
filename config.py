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

# Center of each ArUco in the robot frame (mm), measured by moving the robot over each one.
# Source: proyecto_robotica/scripts/calibracion_robot.json (robot 206, 2026-12-03).
# Marker 3 is out of reach and is not used.
ARUCO_ROBOT_MM = {
    0: (47.06, 144.08),
    1: (-495.67, 153.00),
    2: (37.90, 443.22),
}

# --- Tiles ---
DOMINO_SIZE_MM = (24.1, 48.5)            # (short, long)
DOMINO_THICKNESS_MM = 9.0

# Pool zone in the robot frame (mm): (x_min, y_min, x_max, y_max). Tiles are only looked for here.
POOL_ZONE_ROBOT_MM = (-480.0, 110.0, -40.0, 270.0)
WARP_PX_PER_MM = 3.0                     # resolution of the top-down view of the pool

# --- ROS (rosbridge) ---
ROSBRIDGE_PORT = 9090
REQUEST_TOPIC = "/domino/request"        # std_msgs/Int8: number 0-6
REPORT_TOPIC = "/domino/report"          # std_msgs/String: JSON answer
