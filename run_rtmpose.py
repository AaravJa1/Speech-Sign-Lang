import os
os.environ["QT_QPA_PLATFORM"] = "xcb"
import cv2
import warnings
import torch

import urllib.request
from mmpose.apis import init_model, inference_topdown
from mmpose.registry import VISUALIZERS
from mmpose.structures import merge_data_samples

# -------------------------------------------------------------------------
# PYTORCH 2.6 COMPATIBILITY FIX
# -------------------------------------------------------------------------
# PyTorch 2.6+ now blocks older model files by default for security.
# We override the load function to allow "unsafe" (older) globals
# because we trust the official OpenMMLab weights.
_original_torch_load = torch.load


def patched_torch_load(*args, **kwargs):
    # Force weights_only=False if not specified
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _original_torch_load(*args, **kwargs)


torch.load = patched_torch_load
# -------------------------------------------------------------------------

# Suppress warnings
warnings.filterwarnings("ignore")

# -------------------------------------------------------------------------
# 1. Configuration for RTMPose-WholeBody
# -------------------------------------------------------------------------
MODEL_CFG = 'rtmpose-m_8xb64-270e_coco-wholebody-256x192.py'
MODEL_CHECKPOINT = 'rtmpose-m_simcc-coco-wholebody_pt-aic-coco_270e-256x192-cd5e845c_20230123.pth'

URL_CFG = f"https://raw.githubusercontent.com/open-mmlab/mmpose/main/projects/rtmpose/rtmpose/wholebody_2d_keypoint/{MODEL_CFG}"
URL_CHECKPOINT = f"https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/{MODEL_CHECKPOINT}"


def download_if_missing(filename, url):
    if not os.path.exists(filename):
        print(f"Downloading {filename}...")
        try:
            opener = urllib.request.build_opener()
            opener.addheaders = [('User-agent', 'Mozilla/5.0')]
            urllib.request.install_opener(opener)
            urllib.request.urlretrieve(url, filename)
            print("Download complete.")
        except Exception as e:
            print(f"Error downloading {filename}: {e}")
            raise


def main():
    # ---------------------------------------------------------------------
    # 2. Auto-Download Models
    # ---------------------------------------------------------------------
    print("Checking model files...")
    download_if_missing(MODEL_CFG, URL_CFG)
    download_if_missing(MODEL_CHECKPOINT, URL_CHECKPOINT)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Initializing RTMPose model on {device}...")

    # Initialize model
    try:
        model = init_model(MODEL_CFG, MODEL_CHECKPOINT, device=device)
    except Exception as e:
        print(f"\nCRITICAL ERROR: {e}")
        print("If this is a 'weights_only' error, the patch at the top failed.")
        return

    # Initialize visualizer
    visualizer = VISUALIZERS.build(model.cfg.visualizer)

    # Set drawing style
    model.cfg.visualizer.radius = 3
    model.cfg.visualizer.line_width = 1
    visualizer.set_dataset_meta(model.dataset_meta)

    # ---------------------------------------------------------------------
    # 3. Open Webcam
    # ---------------------------------------------------------------------
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    print("Running... Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # -----------------------------------------------------------------
        # 4. Inference
        # -----------------------------------------------------------------
        results = inference_topdown(model, img_rgb)
        data_samples = merge_data_samples(results)

        # -----------------------------------------------------------------
        # 5. Visualization
        # -----------------------------------------------------------------
        visualizer.add_datasample(
            'result',
            img_rgb,
            data_sample=data_samples,
            draw_gt=False,
            draw_bbox=True,
            show_kpt_idx=False,
            skeleton_style='mmpose',
            show=False,
            wait_time=0
        )

        vis_frame = visualizer.get_image()
        vis_frame_bgr = cv2.cvtColor(vis_frame, cv2.COLOR_RGB2BGR)

        cv2.imshow('RTMPose - Sign Language', vis_frame_bgr)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main()