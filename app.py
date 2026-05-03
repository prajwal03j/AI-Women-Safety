from flask import Flask
import os
import cv2
import numpy as np

from models.yolo_model import load_model
from utils.video_stream import CameraStream
from utils.alert_system import AlertSystem
from utils.tracker import track_camera
from databases.db import init_db, insert_alert
from api.routes import register_routes

app = Flask(__name__)

# =========================
# INIT SYSTEM
# =========================
print("[INFO] Initializing database...")
init_db()

print("[INFO] Loading model...")
model = load_model()

alert_system = AlertSystem()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

video1 = os.path.join(BASE_DIR, "fixed1.mp4")
video2 = os.path.join(BASE_DIR, "fixed2.mp4")

if not os.path.exists(video2):
    fallback = os.path.join(BASE_DIR, "fixed.mp4")
    if os.path.exists(fallback):
        video2 = fallback


# =========================
# DETECT CAMERA
# =========================
def get_webcam():
    for idx in [0, 1, 2]:
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            cap.release()
            print(f"[OK] Webcam found at index {idx}")
            return idx
        cap.release()

    print("[WARNING] No webcam found")
    return None


webcam_index = get_webcam()

cam1_source = webcam_index if webcam_index is not None else video1
cam2_source = video1 if os.path.exists(video1) else webcam_index
cam3_source = video2 if video2 and os.path.exists(video2) else webcam_index


# =========================
# START STREAMS
# =========================
cameras = {
    "cam1": CameraStream(cam1_source),
    "cam2": CameraStream(cam2_source),
    "cam3": CameraStream(cam3_source)
}

for name, cam in cameras.items():
    print(f"[STARTING] {name}")
    cam.start()


# =========================
# RISK SCORE
# =========================
def calculate_risk(label, conf, people_count):
    score = conf * 100 * 0.6

    if label == "person":
        score += 15

    if label in ["car", "bus", "truck", "motorbike"]:
        score += 10

    if people_count >= 4:
        score += 20

    return min(100, round(score, 1))


# =========================
# FRAME GENERATOR
# =========================
def generate_frames(camera_obj, cam_name):

    while True:
        frame = camera_obj.get_frame()

        if frame is None:
            blank = np.zeros((480, 640, 3), dtype=np.uint8)

            cv2.putText(
                blank,
                f"{cam_name.upper()} LOADING...",
                (150, 240),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 255, 255),
                2
            )

            ret, buffer = cv2.imencode(".jpg", blank)

            yield (
                b'--frame\r\n'
                b'Content-Type: image/jpeg\r\n\r\n' +
                buffer.tobytes() +
                b'\r\n'
            )
            continue

        alert_msg = None
        risk_score = 0
        person_count = 0

        results = model(frame, verbose=False)

        for r in results:
            for box in r.boxes:

                cls = int(box.cls[0])
                label = model.names[cls]
                conf = float(box.conf[0])

                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # detect classes
                if label == "person":
                    color = (0, 0, 255)  # RED
                    person_count += 1
                    alert_msg = "Suspicious person detected"

                elif label in ["car", "bus", "truck", "motorbike"]:
                    color = (0, 0, 255)  # RED
                    alert_msg = "Vehicle detected"

                else:
                    color = (0, 255, 0)

                # draw box
                cv2.rectangle(
                    frame,
                    (x1, y1),
                    (x2, y2),
                    color,
                    3
                )

                # label text
                cv2.putText(
                    frame,
                    f"{label} {conf:.2f}",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2
                )

                risk_score = calculate_risk(
                    label,
                    conf,
                    person_count
                )

        # crowd
        if person_count >= 4:
            alert_msg = f"Crowd detected ({person_count})"
            risk_score = min(100, risk_score + 20)

        # overlay text
        if alert_msg:

            loc = track_camera(cam_name)

            insert_alert(
                cam_name,
                alert_msg,
                loc["lat"],
                loc["lng"],
                loc["name"]
            )

            alert_system.trigger(alert_msg)

            cv2.putText(
                frame,
                f"ALERT: {alert_msg}",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 0, 255),
                2
            )

            cv2.putText(
                frame,
                f"Threat Level: {risk_score}%",
                (20, 70),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 255, 255),
                2
            )

        ret, buffer = cv2.imencode(".jpg", frame)

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n\r\n' +
            buffer.tobytes() +
            b'\r\n'
        )


# =========================
# ROUTES
# =========================
register_routes(app, cameras, generate_frames)


# =========================
# RUN
# =========================
if __name__ == "__main__":
    print("[RUNNING] http://127.0.0.1:5000")

    app.run(
        debug=False,
        threaded=True,
        host="0.0.0.0",
        port=5000,
        use_reloader=False
    )