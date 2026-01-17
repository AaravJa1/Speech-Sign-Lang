import os
import numpy as np

DATA_PATH = 'Pro_Data_NPY'

# This is the exact same logic your training script used
actions = np.array(sorted(os.listdir(DATA_PATH)))

print("--- COPY AND PASTE THIS INTO CAMERA.PY ---")
print(f"ACTIONS = np.array({list(actions)})")
print("------------------------------------------")