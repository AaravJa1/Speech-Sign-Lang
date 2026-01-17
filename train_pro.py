import os
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Masking, Dropout, BatchNormalization
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import ModelCheckpoint

# --- CONFIG ---
DATA_PATH = 'Pro_Data_NPY'
MAX_LENGTH = 100
EPOCHS = 150
BATCH_SIZE = 32

# 1. LOAD DATA
print("Loading Dataset...")
if not os.path.exists(DATA_PATH):
    print("Error: Data folder not found. Run process_wlasl.py first.")
    exit()

actions = np.array(sorted(os.listdir(DATA_PATH)))
label_map = {label: num for num, label in enumerate(actions)}

sequences, labels = [], []

for action in actions:
    action_path = os.path.join(DATA_PATH, action)
    file_list = os.listdir(action_path)

    print(f"   - Loading '{action}'...")
    for file_name in file_list:
        res = np.load(os.path.join(action_path, file_name))
        if len(res) < 5: continue
        if len(res) > MAX_LENGTH: res = res[:MAX_LENGTH]
        sequences.append(res)
        labels.append(label_map[action])

X = pad_sequences(sequences, maxlen=MAX_LENGTH, padding='post', dtype='float32')
y = to_categorical(labels).astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.05)

# 2. BUILD MODEL
# Calculate input features dynamically (should be 266 for RTMPose)
input_features = X.shape[2]
print(f"Detected Input Features: {input_features}")

model = Sequential()
model.add(Masking(mask_value=0.0, input_shape=(MAX_LENGTH, input_features)))
model.add(LSTM(128, return_sequences=True, activation='tanh'))
model.add(BatchNormalization())
model.add(Dropout(0.3))
model.add(LSTM(128, return_sequences=False, activation='tanh'))
model.add(BatchNormalization())
model.add(Dropout(0.3))
model.add(Dense(64, activation='relu'))
model.add(Dense(32, activation='relu'))
model.add(Dense(len(actions), activation='softmax'))

model.compile(optimizer='Adam', loss='categorical_crossentropy', metrics=['accuracy'])

# 3. TRAIN
checkpoint = ModelCheckpoint('best_model.keras', monitor='val_accuracy', save_best_only=True, mode='max')
model.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE, validation_data=(X_test, y_test),
          callbacks=[checkpoint])