from PIL import Image
from azure.onnxruntime_predict import ONNXRuntimeObjectDetection

# Load Labels
with open("model/labels.txt", "r") as f:
    labels = [line.strip() for line in f]

# Load Model
model = ONNXRuntimeObjectDetection(
    "model/model.onnx",
    labels
)

# Test Image
image = Image.open("test.jpg")

# Predict
predictions = model.predict_image(image)

print(predictions)
print("Person Count :", len(predictions))