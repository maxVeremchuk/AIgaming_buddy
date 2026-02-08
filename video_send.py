import os
import time
import tempfile
from dataclasses import dataclass

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np

from google import genai
from google.genai import types

import dotenv
dotenv.load_dotenv()


# ---------------------------
# Config
# ---------------------------

# Pick a model that supports video understanding on your account.
# If this fails, try: "gemini-2.0-flash", "gemini-2.0-pro", or your available video-capable model.   gemini-2.0-flash  gemini-2.5-flash-lite
MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")

CAM_INDEX = int(os.environ.get("CAM_INDEX", "0"))

# Recording behavior
TARGET_FPS = float(os.environ.get("TARGET_FPS", "20"))
MIN_RECORD_SECONDS = float(os.environ.get("MIN_RECORD_SECONDS", "1"))   # ignore tiny bursts
STOP_AFTER_NO_HAND_SECONDS = float(os.environ.get("STOP_AFTER_NO_HAND_SECONDS", "0.5"))
WARMUP_SECONDS = float(os.environ.get("WARMUP_SECONDS", "0.5"))

# Frame sampling for Gemini (send every Nth frame to reduce tokens)
SAMPLE_EVERY_N_FRAMES = int(os.environ.get("SAMPLE_EVERY_N_FRAMES", "3"))

# Detection tuning
MIN_DETECTION_CONFIDENCE = float(os.environ.get("MIN_DETECTION_CONFIDENCE", "0.4"))
DETECT_EVERY_N_FRAMES = int(os.environ.get("DETECT_EVERY_N_FRAMES", "1"))  # set >1 if CPU bound

# Optional ROI to reduce false positives and speed up (center crop)
USE_CENTER_ROI = os.environ.get("USE_CENTER_ROI", "1") == "1"
ROI_FRAC_W = float(os.environ.get("ROI_FRAC_W", "0.85"))
ROI_FRAC_H = float(os.environ.get("ROI_FRAC_H", "0.85"))

SAVE_DIR = "./clips"
os.makedirs(SAVE_DIR, exist_ok=True)

# MediaPipe model path
HAND_LANDMARKER_MODEL = os.environ.get("HAND_LANDMARKER_MODEL", "hand_landmarker.task")


# ---------------------------
# MediaPipe hand detector
# ---------------------------

@dataclass
class HandDetectResult:
    present: bool
    score: float  # detection confidence
    debug_mask: any = None
    debug_bbox: tuple | None = None  # (x,y,w,h)


class HandDetector:
    """
    MediaPipe-based hand detector using HandLandmarker.
    Detects if hands are present in the frame.
    """
    def __init__(self, model_path: str = HAND_LANDMARKER_MODEL, num_hands: int = 2):
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=num_hands
        )
        self.detector = vision.HandLandmarker.create_from_options(options)

    def detect(self, bgr_frame) -> HandDetectResult:
        h, w = bgr_frame.shape[:2]
        
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        
        # Create MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Detect hand landmarks
        detection_result = self.detector.detect(mp_image)

        if not detection_result.hand_landmarks:
            return HandDetectResult(False, 0.0, debug_mask=None, debug_bbox=None)

        # Hand(s) detected
        # Calculate bounding box from the first detected hand
        hand_landmarks = detection_result.hand_landmarks[0]
        
        x_coords = [lm.x for lm in hand_landmarks]
        y_coords = [lm.y for lm in hand_landmarks]
        
        x_min = int(min(x_coords) * w)
        x_max = int(max(x_coords) * w)
        y_min = int(min(y_coords) * h)
        y_max = int(max(y_coords) * h)
        
        bbox = (x_min, y_min, x_max - x_min, y_max - y_min)
        
        # Use a confidence score of 1.0 since hand was detected
        score = 1.0

        return HandDetectResult(True, score, debug_mask=None, debug_bbox=bbox)

    def __del__(self):
        if hasattr(self, 'detector'):
            self.detector.close()


# ---------------------------
# Helper functions
# ---------------------------

def get_next_sequence_number() -> int:
    """Find the next available sequence number in clips directory."""
    seq_num = 1
    while os.path.exists(os.path.join(SAVE_DIR, f"seq_{seq_num}")):
        seq_num += 1
    return seq_num


def save_frames_to_disk(frames: list, seq_num: int) -> str:
    """Save frames to clips/seq_N directory and return the directory path."""
    seq_dir = os.path.join(SAVE_DIR, f"seq_{seq_num}")
    os.makedirs(seq_dir, exist_ok=True)
    
    for i, frame in enumerate(frames):
        frame_path = os.path.join(seq_dir, f"frame_{i:04d}.jpg")
        cv2.imwrite(frame_path, frame)
    
    return seq_dir


# ---------------------------
# Gemini image analysis
# ---------------------------

def analyze_frames_with_gemini(frames: list) -> str:
    """
    Send a list of frames (numpy arrays) to Gemini as images.
    """
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set.")

    client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
    print("create client")
    
    # Sample frames at lower rate to reduce token usage
    sampled_frames = frames[::SAMPLE_EVERY_N_FRAMES]
    print(f"Sampled {len(sampled_frames)} frames from {len(frames)} total frames")
    
    # Convert frames to JPEG bytes
    parts = []
    for frame in sampled_frames:
        # Encode frame as JPEG
        _, buffer = cv2.imencode('.jpg', frame)
        image_bytes = buffer.tobytes()
        parts.append(types.Part(
            inline_data=types.Blob(data=image_bytes, mime_type="image/jpeg")
        ))
    
    print(f"Encoded {len(sampled_frames)} frames as images")
    
    # prompt = (
    #     """
    #     You are an ASL (american sign language) interpreter. 
    #     1) Transcribe the user's signing from the attached photo sequence (chronological, left→right).
    #     2) Write couple guesses with approprite probabilities of what the user wants to say and select the most likely one witth the highest probability. in format:
    #     Guess 1: <text> <probability>
    #     Guess 2: <text> <probability>
    #     ...
    #     3) In the end, write the most likely guess with the highest probability in the following format:
    #     Transcript: <text>
    #     """
    # )
    prompt = """
        You are a professional American Sign Language (ASL) interpreter.

        Input:
        - A short, low-FPS video or photo sequence showing a person signing in ASL.
        - Frames are in chronological order.

        Task:
        - Analyze the sequence step-by-step using chain-of-thought reasoning.
        - Provide the final transcription in clear, natural English.

        Output format: 
        Chain-of-thought reasoning:
           Let's think step by step. First gesture show [description], meaning [interpretation].
           Then gesture show [description], meaning [interpretation].
           ...
           In the end we get [final transcription].
        
        Final transcription:
           Transcript: [the complete transcription in natural English]

        Strict rules:
        - Use ONLY visual information from the provided frames.
        - Translate the entire sequence of frames into a natural English sentence.
        - Use standard English grammar and sentence structure in the final transcript.

        If no meaningful ASL content is visible, output an empty string.
        
        Example:
            Input: recognized_words = cat mat
            output: cat on the mat
        """
    
    # Add prompt as the last part
    parts.append(types.Part(text=prompt))
    
    print("Sending frames to Gemini")
    # Provide frames as inline data
    resp = client.models.generate_content(
        model=MODEL,
        contents=types.Content(parts=parts),
    )

    # The SDK typically exposes text at resp.text
    text = (getattr(resp, "text", None) or "").strip()
    return text


# ---------------------------
# Recording logic
# ---------------------------

def _center_roi(frame, frac_w: float, frac_h: float):
    h, w = frame.shape[:2]
    rw = int(w * frac_w)
    rh = int(h * frac_h)
    x0 = (w - rw) // 2
    y0 = (h - rh) // 2
    return frame[y0:y0+rh, x0:x0+rw], (x0, y0, rw, rh)


def main():
    cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)  # CAP_DSHOW often helps on Windows
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera index {CAM_INDEX}.")

    # Try to set FPS (may be ignored by camera driver)
    cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)

    detector = HandDetector(model_path=HAND_LANDMARKER_MODEL, num_hands=2)

    print("Starting webcam. Press 'q' to quit.")
    t0 = time.time()

    recording = False
    recorded_frames = []

    last_hand_time = 0.0
    record_start_time = 0.0
    frame_idx = 0

    # Warmup (auto-exposure settle)
    while time.time() - t0 < WARMUP_SECONDS:
        _ = cap.read()

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                continue

            frame_idx += 1

            # ROI for detection (optional), but record full frame
            detect_frame = frame
            if USE_CENTER_ROI:
                detect_frame, roi = _center_roi(frame, ROI_FRAC_W, ROI_FRAC_H)

            hand_present = False
            score = 0.0
            bbox = None
            mask = None

            if frame_idx % max(1, DETECT_EVERY_N_FRAMES) == 0:
                det = detector.detect(detect_frame)
                hand_present = det.present
                score = det.score
                bbox = det.debug_bbox
                mask = det.debug_mask
            else:
                # If skipping detection, keep last state conservative:
                # treat as "unknown" -> not present (helps stop quickly)
                hand_present = False

            now = time.time()
            if hand_present:
                last_hand_time = now

            # Start recording when hand appears
            if (not recording) and hand_present:
                recording = True
                record_start_time = now
                recorded_frames = []
                print("\n[REC] Hands detected → recording started")

            # If recording, store frames
            if recording:
                # Resize frame to save memory and tokens
                resized_frame = cv2.resize(frame, (1920, 1080))
                recorded_frames.append(resized_frame)

                # Stop if no hand for some time
                if (now - last_hand_time) >= STOP_AFTER_NO_HAND_SECONDS:
                    elapsed = now - record_start_time
                    recording = False

                    if elapsed < MIN_RECORD_SECONDS:
                        # Too short; discard
                        print(f"[SKIP] Clip too short ({elapsed:.2f}s)")
                        recorded_frames = []
                        continue

                    print(f"[STOP] Hands disappeared → {len(recorded_frames)} frames captured ({elapsed:.2f}s)")

                    # Get next sequence number and save frames
                    seq_num = get_next_sequence_number()
                    seq_dir = save_frames_to_disk(recorded_frames, seq_num)
                    print(f"[SAVE] Frames saved to: {seq_dir}")

                    # Send frames to Gemini and print transcription ONLY
                    try:
                        print(f"Sending {len(recorded_frames)} frames to Gemini")
                        transcription = analyze_frames_with_gemini(recorded_frames)
                    except Exception as e:
                        transcription = ""
                        # If you want debug, uncomment:
                        print(f"[Gemini error] {e}")
                    finally:
                        recorded_frames = []

                    # IMPORTANT: output only transcription (as requested)
                    print(transcription)
                    print()  # blank line between clips

            # Optional local preview (comment out if you want headless)
            # Draw a small status label only (does not affect recording)
            preview = frame.copy()
            status = "HAND" if hand_present else "----"
            cv2.putText(preview, f"{status} score={score:.3f}", (12, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow("ASL Capture (press q to quit)", preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
