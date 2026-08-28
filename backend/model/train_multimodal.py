import argparse
import random
from pathlib import Path

import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras import Model, layers
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam

IMG_SIZE = 128
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp", ".tiff", ".tif"}


def load_image(image_path):
    image = cv2.imread(str(image_path))
    if image is None:
        return None
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return image.astype(np.float32) / 255.0


def collect_dataset(dataset_path):
    dataset_path = Path(dataset_path).resolve()
    samples = []
    for class_name, class_value in (("fake", 0), ("real", 1)):
        class_path = dataset_path / class_name
        if not class_path.is_dir():
            raise ValueError(f"Missing dataset folder: {class_path}")
        for path in sorted(class_path.rglob("*")):
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
                samples.append((path, class_value))
    if not samples:
        raise ValueError(f"No images found in {dataset_path / 'real'} and {dataset_path / 'fake'}")
    labels = np.array([label for _, label in samples], dtype=np.int32)
    if len(np.unique(labels)) != 2:
        raise ValueError("Both dataset/real and dataset/fake must contain images.")
    return samples


def load_arrays(samples):
    images, labels = [], []
    for path, label in samples:
        image = load_image(path)
        if image is not None:
            images.append(image)
            labels.append(label)
    if not images:
        raise ValueError("Images could not be decoded.")
    return np.stack(images), np.asarray(labels, dtype=np.float32)


def build_model():
    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3))
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(64, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(128, 3, padding="same", activation="relu")(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(64, activation="relu")(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)
    model = Model(inputs, outputs)
    model.compile(optimizer=Adam(learning_rate=1e-4), loss="binary_crossentropy", metrics=["accuracy"])
    return model


def main():
    repo_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Train a CNN deepfake detector.")
    parser.add_argument("--dataset", default=str(repo_root / "dataset"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--save_path", default=str(repo_root / "deepfake_model.h5"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    samples = collect_dataset(args.dataset)
    train_samples, validation_samples = train_test_split(
        samples, test_size=0.2, random_state=args.seed,
        stratify=[label for _, label in samples],
    )
    train_x, train_y = load_arrays(train_samples)
    validation_x, validation_y = load_arrays(validation_samples)
    augmentation = ImageDataGenerator(
        horizontal_flip=True, rotation_range=8, zoom_range=0.1,
        brightness_range=(0.85, 1.15),
    )
    classes = np.unique(train_y).astype(int)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=train_y.astype(int))
    class_weights = dict(zip(classes, weights))
    model = build_model()
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True),
        ModelCheckpoint(args.save_path, monitor="val_loss", save_best_only=True),
    ]
    print(f"Training images: {len(train_y)}; validation images: {len(validation_y)}")
    print(f"Class counts: fake={np.sum(train_y == 0)} real={np.sum(train_y == 1)}")
    model.fit(
        augmentation.flow(train_x, train_y, batch_size=args.batch_size, seed=args.seed),
        validation_data=(validation_x, validation_y), epochs=args.epochs,
        class_weight=class_weights, callbacks=callbacks,
    )
    model.save(args.save_path)
    print(f"Saved model to {Path(args.save_path).resolve()}")


if __name__ == "__main__":
    main()
