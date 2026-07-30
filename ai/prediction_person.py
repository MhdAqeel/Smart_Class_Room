import os
from PIL import Image
import cv2

from azure.onnxruntime_predict import ONNXRuntimeObjectDetection

# -----------------------------
# Base Directory
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# -----------------------------
# Load Labels
# -----------------------------
LABEL_PATH = os.path.join(BASE_DIR, "model", "labels.txt")

with open(LABEL_PATH, "r") as f:
    labels = [line.strip() for line in f]

# -----------------------------
# Load Azure Model
# -----------------------------
MODEL_PATH = os.path.join(BASE_DIR, "model", "model.onnx")

model = ONNXRuntimeObjectDetection(
    MODEL_PATH,
    labels
)


def predict_frame(frame):

    # OpenCV (BGR) -> PIL (RGB)
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    image = Image.fromarray(image)

    # Detect Persons
    predictions = model.predict_image(image)

    predictions = [
        p for p in predictions
        if p["probability"] >= 0.50
    ]

    # Count Persons
    person_count = len(predictions)

    # Occupancy
    if person_count <= 2:
        occupancy = "LOW"
    elif person_count <= 9:
        occupancy = "MEDIUM"
    else:
        occupancy = "HIGH"

    return occupancy, person_count, predictions