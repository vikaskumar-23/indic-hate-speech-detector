import os

# ONNX Runtime reports its use to Microsoft by default. It reads this once, when it loads, and
# every start of the API runs this file before anything imports onnxruntime.
os.environ["ORT_DISABLE_TELEMETRY"] = "1"
