import os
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
# Open Webcam
# -----------------------------
#cap = cv2.VideoCapture(0)
VIDEO_PATH = os.path.join(BASE_DIR, "videos", "classroom.mp4")
cap = cv2.VideoCapture(VIDEO_PATH)
stream_cap = cv2.VideoCapture(VIDEO_PATH)
if not cap.isOpened():
    print("❌ Cannot open webcam")
else:
    print("✅ Webcam started")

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
            b'Content-Type: image/jpeg\r\n\r\n'
            + frame +
            b'\r\n'
        )
#---------------------//
@app.route("/video_feed")
def video_feed():

    return Response(

        generate_frames(),

        mimetype="multipart/x-mixed-replace; boundary=frame"

    )

# -----------------------------
# Prediction Route
# -----------------------------
@app.route("/prediction")
def prediction():

    ret, frame = cap.read()

# Restart video when it reaches the end
    if not ret:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ret, frame = cap.read()
        frame_no = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        print("Frame :", frame_no)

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

    # Resize image
    #img = cv2.resize(frame, (224, 224))

    # Convert BGR to RGB
    #img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Normalize
    #img = img.astype(np.float32)
    #img = img / 255.0

    # HWC -> CHW
    #img = np.transpose(img, (2, 0, 1))

    # Add batch dimension
    #img = np.expand_dims(img, axis=0)
    #print("Image Shape :", img.shape)

    # Run ONNX Runtime
    #session.run([output_details], {input_details: img})

    #prediction = interpreter.get_tensor(output_details[0]["index"])[0]
    #prediction = session.run(
    #[output_details],
    #{input_details: img}
    #)[0]

    #print("Prediction Shape :", prediction.shape)
    #print(prediction)

    #prediction = prediction[0]
    # Azure returns label directly

    #label = prediction[0].upper()
    #print("====================")
    #print("Prediction :", prediction)
    #print("Label :", label)
    #print("====================")
    #confidence = 100.0
    occupancy, person_count, predictions = predict_frame(frame)

    label = occupancy
    students = person_count

    if person_count > 0:
        confidence = round(
            max(p["probability"] for p in predictions) * 100,
            2
        )
    else:
        confidence = 0

#---------------------------
    #class_id = np.argmax(prediction)

    #label = labels[class_id]

    #confidence = float(prediction[class_id] * 100)
    # Azure ONNX returns the label directly

    #label = prediction[0][0].upper()

    #confidence = 100.0
    # -----------------------------
    # Student Count (Simulation)
    # -----------------------------
    #if label == "LOW":
        #students = 3
    #elif label == "MEDIUM":
    #    students = 10
    #else:
    #    students = 20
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

    # -----------------------------
    # AC Recommendation
    # -----------------------------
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
    # Current Time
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
            debug=True
        )
    finally:
        cap.release()
        stream_cap.release()