import os

# --- FIX: Force Qt to use XCB (Fixes black screen/crash on Linux) ---
os.environ["QT_QPA_PLATFORM"] = "xcb"

import cv2
import numpy as np
import torch
import warnings
import urllib.request
from tensorflow.keras.models import load_model
from mmpose.apis import init_model, inference_topdown
from mmpose.registry import VISUALIZERS
from mmpose.structures import merge_data_samples

# --- PYTORCH 2.6 FIX ---
_original_torch_load = torch.load


def patched_torch_load(*args, **kwargs):
    if 'weights_only' not in kwargs: kwargs['weights_only'] = False
    return _original_torch_load(*args, **kwargs)


torch.load = patched_torch_load
warnings.filterwarnings("ignore")

# --- CONFIG ---
MODEL_PATH = 'best_model.keras'

# ✅ MUST BE ALPHABETICAL (Matches train_pro.py sorting)
ACTIONS = np.array(['before', 'candy', 'chair', 'clothes', 'computer', 'cousin',
                    'deaf', 'drink', 'fine', 'go', 'help', 'no', 'thin', 'walk', 'who'])

MAX_LENGTH = 100
CONFIDENCE_THRESHOLD = 0.75

# RTMPose Config
MODEL_CFG = 'rtmpose-m_8xb64-270e_coco-wholebody-256x192.py'
MODEL_CKPT = 'rtmpose-m_simcc-coco-wholebody_pt-aic-coco_270e-256x192-cd5e845c_20230123.pth'
URL_CFG = f"https://raw.githubusercontent.com/open-mmlab/mmpose/main/projects/rtmpose/rtmpose/wholebody_2d_keypoint/{MODEL_CFG}"
URL_CKPT = f"https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/{MODEL_CKPT}"


def download_if_missing(filename, url):
    if not os.path.exists(filename):
        print(f"Downloading {filename}...")
        opener = urllib.request.build_opener()
        opener.addheaders = [('User-agent', 'Mozilla/5.0')]
        urllib.request.install_opener(opener)
        urllib.request.urlretrieve(url, filename)


def extract_keypoints(results, width, height):
    """ Safely extracts keypoints, handling cases where no person is found """
    if results is None or len(results) == 0:
        return np.zeros(133 * 2)

    pred_instances = results[0].pred_instances

    # ✅ FIX: Check if 'keypoints' exists AND is not empty
    if 'keypoints' not in pred_instances or len(pred_instances.keypoints) == 0:
        return np.zeros(133 * 2)

    # Now it is safe to access [0]
    keypoints = pred_instances.keypoints[0]
    normalized = []
    for x, y in keypoints:
        normalized.append(x / width)
        normalized.append(y / height)
    return np.array(normalized)


# --- INITIALIZE ---
print("Loading Keras Model...")
if not os.path.exists(MODEL_PATH):
    print(f"ERROR: {MODEL_PATH} not found. Did you run train_pro.py?")
    exit()

model = load_model(MODEL_PATH)

print("Loading RTMPose...")
download_if_missing(MODEL_CFG, URL_CFG)
download_if_missing(MODEL_CKPT, URL_CKPT)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
pose_model = init_model(MODEL_CFG, MODEL_CKPT, device=device)

visualizer = VISUALIZERS.build(pose_model.cfg.visualizer)
pose_model.cfg.visualizer.radius = 3
pose_model.cfg.visualizer.line_width = 1
visualizer.set_dataset_meta(pose_model.dataset_meta)

# --- LOOP ---
cap = cv2.VideoCapture(0)
sequence = []
sentence = []
frame_count = 0

print("Camera Started. Press 'q' to quit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break
    frame_count += 1

    # 1. RTMPose Inference
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = inference_topdown(pose_model, img_rgb)

    # 2. Draw Skeleton
    data_samples = merge_data_samples(results)
    visualizer.add_datasample(
        'result', img_rgb, data_sample=data_samples,
        draw_gt=False, draw_bbox=True, show_kpt_idx=False,
        skeleton_style='mmpose', show=False, wait_time=0
    )
    vis_frame = visualizer.get_image()
    vis_frame_bgr = cv2.cvtColor(vis_frame, cv2.COLOR_RGB2BGR)

    # 3. Prediction Logic
    h, w, _ = frame.shape
    keypoints = extract_keypoints(results, w, h)

    # Only add to sequence if we actually detected a person (not all zeros)
    # This prevents the AI from predicting "Computer" when looking at a wall
    if np.sum(keypoints) > 0:
        sequence.append(keypoints)
        sequence = sequence[-MAX_LENGTH:]

        # Predict every 5 frames
        if len(sequence) == MAX_LENGTH and frame_count % 5 == 0:
            input_data = np.expand_dims(sequence, axis=0)
            res = model.predict(input_data, verbose=0)[0]

            best_idx = np.argmax(res)

            # ✅ FIX: Safety check for Model vs List mismatch
            if best_idx < len(ACTIONS):
                confidence = res[best_idx]
                if confidence > CONFIDENCE_THRESHOLD:
                    current_word = ACTIONS[best_idx]

                    if len(sentence) == 0 or current_word != sentence[-1]:
                        sentence.append(current_word)
                        if len(sentence) > 5: sentence = sentence[-5:]

                    cv2.putText(vis_frame_bgr, f"{current_word} ({int(confidence * 100)}%)",
                                (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv2.LINE_AA)
            else:
                print(f"⚠️ ERROR: Model predicted index {best_idx}, but ACTIONS only has {len(ACTIONS)} items.")
                print("Did you retrain the model after changing the word list?")

    # Display Sentence
    cv2.rectangle(vis_frame_bgr, (0, h - 40), (w, h), (245, 117, 16), -1)
    cv2.putText(vis_frame_bgr, ' '.join(sentence), (10, h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.imshow('Sign Language AI', vis_frame_bgr)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()