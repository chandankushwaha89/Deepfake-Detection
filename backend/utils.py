import cv2
import numpy as np
from pathlib import Path
from tensorflow.keras.models import load_model

IMG_SIZE = 128
MAX_SEQUENCE_LENGTH = 16

model_path = Path(__file__).resolve().parents[1] / "deepfake_model.h5"
model = load_model(str(model_path))
model_input_shape = tuple(model.input_shape)
sequence_model = len(model_input_shape) == 5


def preprocess_frame(img_path):
    img = cv2.imread(str(img_path))
    if img is None:
        raise ValueError(f"Unable to read image: {img_path}")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    return img.astype(np.float32) / 255.0


def prepare_frame_sequence(frame_paths, sequence_length=MAX_SEQUENCE_LENGTH):
    frames = [preprocess_frame(p) for p in frame_paths]
    if not frames:
        raise ValueError("No frames available for prediction.")

    if len(frames) >= sequence_length:
        indices = np.linspace(0, len(frames) - 1, sequence_length, dtype=int)
        frames = [frames[i] for i in indices]
    else:
        while len(frames) < sequence_length:
            frames.append(frames[-1])
    return np.expand_dims(np.stack(frames, axis=0), axis=0)


def predict_frame_single(img_path):
    img = preprocess_frame(img_path)
    img_batch = np.expand_dims(img, axis=0)
    pred = model.predict(img_batch, verbose=0)[0][0]
    return float(pred)


def predict_sequence(frame_paths):
    if sequence_model:
        sequence = prepare_frame_sequence(frame_paths)
        pred = model.predict(sequence, verbose=0)[0][0]
        return float(pred)

    preds = [predict_frame_single(p) for p in frame_paths]
    return float(np.mean(preds))


def predict_frame(img_path):
    if sequence_model:
        return predict_sequence([img_path])
    return predict_frame_single(img_path)