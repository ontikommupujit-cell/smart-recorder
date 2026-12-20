import os
import sys
import subprocess
PACKAGES=['numpy','onnxruntime','opencv-python','soundfile','sound device']
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", *PACKAGES])
import collections, queue, threading, time, urllib.request, zipfile
import cv2, numpy as np, onnxruntime, soundfile 
MODEL_URL = "https://codingal.s3.ap-south-1.amazonaws.com/media/blackops/lesson-plan-assets/M6_model_silero_vad-3183.zip"
HERE = os.path.dirname(os.path.abspath(_file_))
MODEL = os.path.join(HERE, "models", "silero_vad", "silero_vad.onnx")
if not os.path.exists(MODEL):
    zipfile.ZipFile(urllib.request.urlretrieve (MODEL_URL)[0]).extractall(os.path.join(HERE, "models"))
RATE, FRAME = 16000, 512 
START, STOP, HOLD = 0.5, 0.35, 6
FILE = sys.argv[sys.argv.index("--file") + 1] if "--file" in sys.argv else None
TEST = "--test" in sys.argv
options = onnxruntime.SessionOptions()
options.intra_op_num_threads = 1
vad = onnxruntime.InferenceSession (MODEL, options)
state = {"memory": np.zeros((2, 1, 128), np.float32), "before": np.zeros (64, np.float32), "speaking": False, "hold": 0,
          "kept": [], "pieces": 0, "frames": 0, "chances": collections.deque([0.0] 150, maxlen=150), "saved": "", "running": True