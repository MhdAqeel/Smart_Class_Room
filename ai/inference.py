import os
import cv2
import numpy as np
import tensorflow as tf
from prediction import prediction_data
# -----------------------------
# Load Labels
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

with open(os.path.join(BASE_DIR, "model", "labels.txt"), "r") as f:
    labels = [line.strip().split(" ", 1)[1] for line in f]

# -----------------------------
# Load Model
# -----------------------------
MODEL_PATH = os.path.join(BASE_DIR, "model", "model.tflite")

interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# -----------------------------
# Open Webcam
# -----------------------------
cap = cv2.VideoCapture("videos/classroom.mp4")

if not cap.isOpened():
    print("ERROR: Cannot open webcam")
    exit()

print("Webcam started")
print("Press Q to quit")

while True:

    ret, frame = cap.read()

    if not ret:
        print("ERROR: Failed to read frame from webcam")
        break
    print("Frame received")
    # Resize image
    img = cv2.resize(frame, (224, 224))

    # Convert BGR → RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # Normalize
    img = img.astype(np.float32) / 255.0

    # Add batch dimension
    img = np.expand_dims(img, axis=0)

    # Run inference
    interpreter.set_tensor(input_details[0]["index"], img)
    interpreter.invoke()

    prediction = interpreter.get_tensor(output_details[0]["index"])[0]

    class_id = np.argmax(prediction)

    label = labels[class_id]

    confidence = prediction[class_id] * 100
    prediction_data["occupancy"] = label
    prediction_data["confidence"] = round(confidence,2)
    # Display prediction
    cv2.putText(
        frame,
        f"{label} ({confidence:.1f}%)",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2,
    )
    print(label, confidence)
    cv2.imshow("Smart Classroom Edge AI", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()