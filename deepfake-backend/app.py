from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel  # <--- Added this import
import numpy as np
import tensorflow as tf
from PIL import Image
import io
import cv2
import tempfile
import os

# ----------------------------
# Load TFLite Model (once)
# ----------------------------

MODEL_PATH = "models/deepfake_detector_mobile_float32.tflite"

print("🔄 Loading TFLite model...")
try:
    interpreter = tf.lite.Interpreter(model_path=MODEL_PATH)
    interpreter.allocate_tensors()
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    print("✅ Model loaded successfully")
except Exception as e:
    print(f"❌ Error loading model: {e}")

# ----------------------------
# FastAPI App
# ----------------------------

app = FastAPI(title="Deepfake Detection API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "https://deepfakessy.vercel.app"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ----------------------------
# Data Models (New)
# ----------------------------
class UserLogin(BaseModel):
    email: str
    name: str
    google_id: str
    picture: str | None = None

# ----------------------------
# Video Detection Config
# ----------------------------
MAX_VIDEO_DURATION_SECONDS = 30
NUM_FRAMES_TO_SAMPLE = 16

# ----------------------------
# Helper function (image) — UNCHANGED
# ----------------------------

def preprocess_image(image_bytes):
    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    img = img.resize((224, 224)) # Your correct size

    img_array = np.array(img).astype(np.float32)
    img_array = (img_array / 127.5) - 1.0 # Your correct normalization
    img_array = np.expand_dims(img_array, axis=0)

    return img_array

# ----------------------------
# Helper function (video frame) — NEW
# Reuses the exact same normalization logic as preprocess_image,
# just adapted for an OpenCV BGR numpy frame instead of raw image bytes.
# ----------------------------

def preprocess_frame(frame_bgr):
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    frame_resized = cv2.resize(frame_rgb, (224, 224))

    frame_array = frame_resized.astype(np.float32)
    frame_array = (frame_array / 127.5) - 1.0  # Same normalization as image path
    frame_array = np.expand_dims(frame_array, axis=0)

    return frame_array


def run_inference(input_tensor):
    """Runs the already-loaded TFLite interpreter on a single preprocessed tensor.
    Shared by both the image and video paths so both use the identical model."""
    interpreter.set_tensor(input_details[0]['index'], input_tensor)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]['index'])[0][0]
    return float(output)

# ----------------------------
# API Endpoints
# ----------------------------

@app.get("/")
def home():
    return {"message": "Deepfake Detection API is running"}

# ✅ ADDED THIS FUNCTION SO LOGIN WORKS WITHOUT DATABASE
@app.post("/login")
def login_user(user: UserLogin):
    print(f"👀 Login received for: {user.email}")
    return {"status": "success", "message": "User logged in (No DB Mode)"}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()

    # Preprocess image
    input_data = preprocess_image(image_bytes)

    # Set tensor
    interpreter.set_tensor(input_details[0]['index'], input_data)

    # Run inference
    interpreter.invoke()

    # Get output
    output = interpreter.get_tensor(output_details[0]['index'])[0][0]

    # Logic: usually < 0.5 is Real, > 0.5 is Fake (depending on training)
    label = "FAKE" if output > 0.5 else "REAL"
    confidence = float(output if output > 0.5 else (1 - output))

    return {
        "prediction": label,
        "confidence": round(confidence * 100, 2)
    }

# ----------------------------
# NEW: Video Prediction Endpoint
# ----------------------------

@app.post("/predict/video")
async def predict_video(file: UploadFile = File(...)):
    video_bytes = await file.read()

    # Save uploaded video to a temp file (OpenCV needs a file path)
    suffix = os.path.splitext(file.filename or "")[1] or ".mp4"
    tmp_path = None

    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            tmp_file.write(video_bytes)
            tmp_path = tmp_file.name

        cap = cv2.VideoCapture(tmp_path)

        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Could not read video file. It may be corrupted or in an unsupported format.")

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if fps <= 0 or total_frames <= 0:
            cap.release()
            raise HTTPException(status_code=400, detail="Could not determine video duration. The file may be corrupted.")

        duration_seconds = total_frames / fps

        # ---- Backend duration validation ----
        if duration_seconds > MAX_VIDEO_DURATION_SECONDS + 0.5:
            cap.release()
            raise HTTPException(
                status_code=400,
                detail=f"Video is too long ({duration_seconds:.1f}s). Maximum allowed duration is {MAX_VIDEO_DURATION_SECONDS} seconds."
            )

        # ---- Extract 16 evenly spaced frames ----
        frame_indices = np.linspace(0, total_frames - 1, NUM_FRAMES_TO_SAMPLE, dtype=int)

        frame_probabilities = []
        frame_results = []

        for idx in frame_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ret, frame = cap.read()
            if not ret:
                continue  # skip unreadable frame, don't fail the whole request

            input_tensor = preprocess_frame(frame)
            fake_probability = run_inference(input_tensor)

            frame_probabilities.append(fake_probability)
            frame_results.append({
                "frame_index": int(idx),
                "fake_probability": round(fake_probability * 100, 2)
            })

        cap.release()

        if len(frame_probabilities) == 0:
            raise HTTPException(status_code=400, detail="Could not extract any readable frames from the video.")

        # ---- Average fake probability across frames ----
        avg_probability = float(np.mean(frame_probabilities))
        label = "FAKE" if avg_probability > 0.5 else "REAL"
        confidence = avg_probability if avg_probability > 0.5 else (1 - avg_probability)

        return {
            "prediction": label,
            "confidence": round(confidence * 100, 2),
            "frames_analyzed": len(frame_probabilities),
            "duration_seconds": round(duration_seconds, 2),
            "frame_results": frame_results
        }

    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)