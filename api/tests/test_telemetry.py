import os
import subprocess
import sys

# Prints the switch at the moment onnxruntime is imported, in a fresh process.
WATCH = """
import os, sys
def watch(event, args):
    if event == "import" and args[0] == "onnxruntime":
        print("switch:", os.environ.get("ORT_DISABLE_TELEMETRY"))
sys.addaudithook(watch)
import app.main
"""


def test_onnx_runtime_telemetry_is_off_before_the_library_loads():
    env = {k: v for k, v in os.environ.items() if k != "ORT_DISABLE_TELEMETRY"}
    result = subprocess.run(
        [sys.executable, "-c", WATCH], env=env, capture_output=True, text=True, check=True
    )
    assert result.stdout.split("\n")[0] == "switch: 1"
