import onnxruntime as ort

session = ort.InferenceSession("model.onnx")

print("===== INPUTS =====")
for i in session.get_inputs():
    print("Name :", i.name)
    print("Shape:", i.shape)
    print("Type :", i.type)
    print()

print("===== OUTPUTS =====")
for o in session.get_outputs():
    print("Name :", o.name)
    print("Shape:", o.shape)
    print("Type :", o.type)
    print()