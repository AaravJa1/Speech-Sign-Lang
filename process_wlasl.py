import os
import json
import cv2
import numpy as np
import torch
import warnings
import urllib.request
from mmpose.apis import init_model, inference_topdown

# --- PYTORCH 2.6 FIX ---
_original_torch_load = torch.load


def patched_torch_load(*args, **kwargs):
    if 'weights_only' not in kwargs: kwargs['weights_only'] = False
    return _original_torch_load(*args, **kwargs)


torch.load = patched_torch_load
warnings.filterwarnings("ignore")

# --- CONFIG ---
VIDEOS_ROOT = 'videos'
JSON_PATH = 'WLASL_v0.3.json'
OUTPUT_PATH = 'Pro_Data_NPY'

# Your manually selected "Best" words
TARGET_WORDS = ['drink', 'computer', 'before', 'chair', 'go', 'clothes', 'who', 'candy', 'cousin', 'deaf', 'fine',
                'help', 'no', 'thin', 'walk']

# RTMPose Config
MODEL_CFG = 'rtmpose-m_8xb64-270e_coco-wholebody-256x192.py'
MODEL_CKPT = 'rtmpose-m_simcc-coco-wholebody_pt-aic-coco_270e-256x192-cd5e845c_20230123.pth'
URL_CFG = f"https://raw.githubusercontent.com/open-mmlab/mmpose/main/projects/rtmpose/rtmpose/wholebody_2d_keypoint/{MODEL_CFG}"
URL_CKPT = f"https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/{MODEL_CKPT}"

if not os.path.exists(OUTPUT_PATH): os.makedirs(OUTPUT_PATH)


def download_if_missing(filename, url):
    if not os.path.exists(filename):
        print(f"Downloading {filename}...")
        opener = urllib.request.build_opener()
        opener.addheaders = [('User-agent', 'Mozilla/5.0')]
        urllib.request.install_opener(opener)
        urllib.request.urlretrieve(url, filename)


def get_rtmpose_keypoints(results, width, height):
    if results is None or len(results) == 0:
        return np.zeros(133 * 2)
    pred_instances = results[0].pred_instances
    keypoints = pred_instances.keypoints[0]

    normalized_kps = []
    for x, y in keypoints:
        normalized_kps.append(x / width)
        normalized_kps.append(y / height)
    return np.array(normalized_kps)


def augment_and_save(data, save_base_path):
    """ Generates SAFE versions of the data (Zoom & Shift only) """
    data = np.array(data)  # Shape: (Frames, 266)

    # 1. Save Original
    np.save(f"{save_base_path}.npy", data)

    # Reshape for easier math: (Frames, 133, 2)
    frames, _ = data.shape
    reshaped = data.reshape(frames, 133, 2)

    # --- REMOVED FLIP OPERATION (It causes anatomy bugs) ---

    # 2. ZOOM (Scale)
    # Scale from center (0.5, 0.5)
    zoom = reshaped.copy()
    zoom = (zoom - 0.5) * 1.1 + 0.5
    np.save(f"{save_base_path}_zoom.npy", zoom.reshape(frames, 266))

    # 3. SHIFT (Move Left)
    shift = reshaped.copy()
    shift[:, :, 0] = shift[:, :, 0] - 0.05
    np.save(f"{save_base_path}_shift.npy", shift.reshape(frames, 266))

    # 4. SHIFT (Move Right)
    shift_r = reshaped.copy()
    shift_r[:, :, 0] = shift_r[:, :, 0] + 0.05
    np.save(f"{save_base_path}_shift_r.npy", shift_r.reshape(frames, 266))


# --- INDEX FILES ---
print("🔍 Indexing Video Files...")
video_map = {}
for root, dirs, files in os.walk(VIDEOS_ROOT):
    for file in files:
        if file.endswith(".mp4"):
            clean_id = file.split('.')[0].lstrip('0')
            if not clean_id: clean_id = "0"
            video_map[clean_id] = os.path.join(root, file)

# --- PROCESSING ---
print("Initializing RTMPose...")
download_if_missing(MODEL_CFG, URL_CFG)
download_if_missing(MODEL_CKPT, URL_CKPT)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = init_model(MODEL_CFG, MODEL_CKPT, device=device)

print("📂 Loading WLASL Index...")
with open(JSON_PATH, 'r') as f:
    wlasl_data = json.load(f)

for entry in wlasl_data:
    word = entry['gloss']
    if word not in TARGET_WORDS: continue

    print(f"🚀 Processing: {word}...")
    word_dir = os.path.join(OUTPUT_PATH, word)
    if not os.path.exists(word_dir): os.makedirs(word_dir)

    processed_count = 0

    for instance in entry['instances']:
        video_id_json = str(instance['video_id']).lstrip('0')

        if video_id_json not in video_map: continue

        # Output path check
        save_path = os.path.join(word_dir, f"{video_id_json}")
        if os.path.exists(f"{save_path}.npy"):
            processed_count += 1
            continue

        cap = cv2.VideoCapture(video_map[video_id_json])
        frames_data = []

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret: break
            h, w, _ = frame.shape
            results = inference_topdown(model, frame)
            kps = get_rtmpose_keypoints(results, w, h)
            frames_data.append(kps)

        cap.release()

        if len(frames_data) > 5:
            # THIS IS THE MAGIC LINE
            augment_and_save(frames_data, save_path)
            processed_count += 1

    print(f"   --> Saved {processed_count} videos (x4 variations = {processed_count * 4} samples)")

print("✅ Done! You now have 4x the data.")