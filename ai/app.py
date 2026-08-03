import os
import time
import cv2
import numpy as np
import onnxruntime as ort
from prediction_person import predict_frame
from datetime import datetime
from flask import Flask, jsonify, Response, send_from_directory
from flask_cors import CORS

# -----------------------------
# Flask App
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

FRONTEND_DIR = os.path.join(BASE_DIR, "..", "frontend")
app = Flask(
    __name__,
    static_folder=FRONTEND_DIR,
    static_url_path=""
)
CORS(app)

# -----------------------------
# Open Webcam or Video Source
# -----------------------------
import threading

VIDEO_PATH = os.path.join(BASE_DIR, "videos", "classroom.mp4")

if os.path.exists(VIDEO_PATH):
    cap = cv2.VideoCapture(VIDEO_PATH)
    source_name = VIDEO_PATH
else:
    cap = cv2.VideoCapture(0)
    source_name = "camera"

if not cap.isOpened():
    print("ERROR: Cannot open video source")
else:
    print(f"Video source started: {source_name}")

# -----------------------------
# Shared state: one inference loop feeds both /prediction and /video_feed
# so they always describe the exact same frame instead of drifting apart.
# -----------------------------
state_lock = threading.Lock()
latest_state = {
    "frame_jpeg": None,      # annotated frame, JPEG-encoded bytes, for /video_feed
    "occupancy": "LOW",
    "students": 0,
    "confidence": 0,
    "ac": "OFF",
    "temperature": "OFF",
    "energySaving": True,
    "time": datetime.now().strftime("%H:%M:%S"),
    "error": None,
}


def inference_loop():
    """Single background loop: reads one frame, runs detection once,
    draws annotations, and stores everything in latest_state. Both
    routes below just read latest_state instead of touching the
    video source or the model directly."""
    while True:
        success, frame = cap.read()

        # Restart video when it ends
        if not success:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            success, frame = cap.read()

        if not success:
            with state_lock:
                latest_state["error"] = "Video Error"
            time.sleep(0.5)
            continue

        occupancy, person_count, predictions = predict_frame(frame)

        if person_count > 0:
            confidence = round(max(p["probability"] for p in predictions) * 100, 2)
        else:
            confidence = 0

        if person_count <= 2:
            ac, temperature, energy_saving = "OFF", "OFF", True
        elif person_count <= 9:
            ac, temperature, energy_saving = "ON", "24°C", True
        else:
            ac, temperature, energy_saving = "ON", "20°C", False

        # Draw annotations for the video stream
        height, width, _ = frame.shape
        for p in predictions:
            box = p["boundingBox"]
            left = int(box["left"] * width)
            top = int(box["top"] * height)
            w = int(box["width"] * width)
            h = int(box["height"] * height)
            cv2.rectangle(frame, (left, top), (left + w, top + h), (0, 255, 0), 2)
            cv2.putText(
                frame, f'Person {p["probability"]*100:.1f}%',
                (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
            )
        cv2.putText(frame, f"Students : {person_count}", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.putText(frame, f"Occupancy : {occupancy}", (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        ret, buffer = cv2.imencode(".jpg", frame)

        print(
            f"Occupancy: {occupancy} | Students: {person_count} | "
            f"Confidence: {confidence:.2f}% | AC: {ac} | Temperature: {temperature}"
        )

        with state_lock:
            latest_state.update({
                "frame_jpeg": buffer.tobytes() if ret else latest_state["frame_jpeg"],
                "occupancy": occupancy,
                "students": person_count,
                "confidence": round(confidence, 2),
                "ac": ac,
                "temperature": temperature,
                "energySaving": energy_saving,
                "time": datetime.now().strftime("%H:%M:%S"),
                "error": None,
            })

        time.sleep(0.03)


threading.Thread(target=inference_loop, daemon=True).start()

# -----------------------------
# Home Route
# -----------------------------
@app.route("/")
def home():
    return send_from_directory(FRONTEND_DIR, "index.html")


def generate_frames():
    while True:
        with state_lock:
            frame = latest_state["frame_jpeg"]

        if frame is not None:
            yield (
                b'--frame\r\n'
                b'Content-Type: image/jpeg\r\n'
                b'Content-Length: ' + str(len(frame)).encode() + b'\r\n'
                b'Cache-Control: no-store\r\n'
                b'\r\n' + frame + b'\r\n'
            )
        time.sleep(0.03)


@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store, no-cache, must-revalidate, max-age=0"}
    )


# -----------------------------
# Prediction Route
# -----------------------------
@app.route("/prediction")
def prediction():
    with state_lock:
        if latest_state["error"]:
            return jsonify({
                "occupancy": "Video Error",
                "students": 0,
                "confidence": 0,
                "ac": "OFF",
                "temperature": "-",
                "energySaving": False,
                "time": datetime.now().strftime("%H:%M:%S")
            })

        return jsonify({
            "occupancy": latest_state["occupancy"],
            "students": latest_state["students"],
            "confidence": latest_state["confidence"],
            "ac": latest_state["ac"],
            "temperature": latest_state["temperature"],
            "energySaving": latest_state["energySaving"],
            "time": latest_state["time"]
        })


# -----------------------------
# Run Flask
# -----------------------------
if __name__ == "__main__":
    try:
        app.run(
            host="0.0.0.0",
            port=5000,
            debug=False,
            threaded=True
        )
    finally:
        cap.release()