import urllib.request
import os

# URLs
hand_url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
pose_url = "https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker/float16/1/pose_landmarker.task"

def download_file(url, filename):
    print(f"⬇️ Downloading {filename}...")
    try:
        urllib.request.urlretrieve(url, filename)
        print(f"✅ Saved {filename} ({os.path.getsize(filename) / 1024 / 1024:.2f} MB)")
    except Exception as e:
        print(f"❌ Failed to download {filename}: {e}")

# Download both
download_file(hand_url, "hand_landmarker.task")
download_file(pose_url, "pose_landmarker.task")