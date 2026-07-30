import os
import time
import cv2
import numpy as np
#import tensorflow as tf
import onnxruntime as ort
from prediction_person import predict_frame
from datetime import datetime
#from flask import Flask, jsonify, Response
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
# Load Labels
# -----------------------------
#BASE_DIR = os.path.dirname(os.path.abspath(__file__))
#this is a commit message
#with open(os.path.join(BASE_DIR, "model", "labels.txt"), "r") as f:
  #  labels = [line.strip().split(" ", 1)[1] for line in f]
#with open(os.path.join(BASE_DIR, "model", "labels.txt"), "r") as f:
  #  labels = [line.strip() for line in f]
# -----------------------------
# Load TensorFlow Lite Model
# -----------------------------
#MODEL_PATH = os.path.join(BASE_DIR, "model", "model.tflite")
#MODEL_PATH = os.path.join(BASE_DIR, "model", "model.onnx")
#session = ort.InferenceSession(MODEL_PATH)

#input_details = interpreter.get_input_details()
#output_details = interpreter.get_output_details()

#input_info = session.get_inputs()[0]
#output_info = session.get_outputs()[0]

#input_details = input_info.name
#output_details = output_info.name

#print("Input Name :", input_info.name)
#print("Input Shape:", input_info.shape)
#print("Input Type :", input_info.type)

#print("Output Name :", output_info.name)
#print("Output Shape:", output_info.shape)

#print("✅ ONNX model loaded")


# -----------------------------
# Open Webcam or Video Source
# -----------------------------
VIDEO_PATH = os.path.join(BASE_DIR, "videos", "classroom.mp4")

if os.path.exists(VIDEO_PATH):
    cap = cv2.VideoCapture(VIDEO_PATH)
    stream_cap = cv2.VideoCapture(VIDEO_PATH)
    source_name = VIDEO_PATH
else:
    cap = cv2.VideoCapture(0)
    stream_cap = cv2.VideoCapture(0)
    source_name = "camera"

if not cap.isOpened() or not stream_cap.isOpened():
    print("ERROR: Cannot open video source")
else:
    print(f"Video source started: {source_name}")

# -----------------------------
# Home Route
# -----------------------------
@app.route("/")
def home():
    return send_from_directory(FRONTEND_DIR, "index.html")

def generate_frames():

    while True:

        success, frame = stream_cap.read()

        # Restart video when it ends
        if not success:
            stream_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            success, frame = stream_cap.read()

        if not success:
            break

        # -----------------------------
        # AI Detection
        # -----------------------------
        occupancy, person_count, predictions = predict_frame(frame)

        height, width, _ = frame.shape

        for p in predictions:

            box = p["boundingBox"]

            left = int(box["left"] * width)
            top = int(box["top"] * height)
            w = int(box["width"] * width)
            h = int(box["height"] * height)

            # Draw green rectangle
            cv2.rectangle(
                frame,
                (left, top),
                (left + w, top + h),
                (0, 255, 0),
                2
            )

            # Draw label
            cv2.putText(
                frame,
                f'Person {p["probability"]*100:.1f}%',
                (left, top - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )

        # Student count
        cv2.putText(
            frame,
            f"Students : {person_count}",
            (20, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        # Occupancy
        cv2.putText(
            frame,
            f"Occupancy : {occupancy}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        # Encode frame
        ret, buffer = cv2.imencode(".jpg", frame)

        if not ret:
            continue

        frame = buffer.tobytes()

        yield (
            b'--frame\r\n'
            b'Content-Type: image/jpeg\r\n'
            b'Content-Length: ' + str(len(frame)).encode() + b'\r\n'
            b'Cache-Control: no-store\r\n'
            b'\r\n' + frame + b'\r\n'
        )
        time.sleep(0.03)
#---------------------//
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
    ret, frame = cap.read()

    if not ret:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ret, frame = cap.read()

    if not ret:
        return jsonify({
            "occupancy": "Video Error",
            "students": 0,
            "confidence": 0,
            "ac": "OFF",
            "temperature": "-",
            "energySaving": False,
            "time": datetime.now().strftime("%H:%M:%S")
        })

    occupancy, person_count, predictions = predict_frame(frame)
    label = occupancy
    students = person_count

    if person_count > 0:
        confidence = round(max(p["probability"] for p in predictions) * 100, 2)
    else:
        confidence = 0

    if person_count <= 2:
        ac = "OFF"
        temperature = "OFF"
        energySaving = True
    elif person_count <= 9:
        ac = "ON"
        temperature = "24°C"
        energySaving = True
    else:
        ac = "ON"
        temperature = "20°C"
        energySaving = False

    print(
        f"Occupancy: {label} | "
        f"Students: {students} | "
        f"Confidence: {confidence:.2f}% | "
        f"AC: {ac} | "
        f"Temperature: {temperature}"
    )

    currentTime = datetime.now().strftime("%H:%M:%S")

    return jsonify({
        "occupancy": label,
        "students": students,
        "confidence": round(confidence, 2),
        "ac": ac,
        "temperature": temperature,
        "energySaving": energySaving,
        "time": currentTime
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
        stream_cap.release()