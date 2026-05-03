import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

CAMERA_SOURCES = {
    "cam1": 0,  # webcam
    "cam2": os.path.join(BASE_DIR, "videos", "fixed1.mp4"),
    "cam3": os.path.join(BASE_DIR, "videos", "fixed2.mp4"),
}