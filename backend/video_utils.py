import cv2
import os
from pathlib import Path

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".gif",
    ".webp",
    ".tiff",
    ".tif",
}


def extract_frames(video_path, output_folder="frames", max_frames=30):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)

    extension = Path(video_path).suffix.lower()
    frames = []

    if extension in IMAGE_EXTENSIONS:
        image = cv2.imread(video_path)
        if image is None:
            return []

        frame_path = os.path.join(output_folder, "frame_0.jpg")
        cv2.imwrite(frame_path, image)
        frames.append(frame_path)
        return frames

    cap = cv2.VideoCapture(video_path)
    count = 0

    while cap.isOpened() and count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break

        frame_path = f"{output_folder}/frame_{count}.jpg"
        cv2.imwrite(frame_path, frame)
        frames.append(frame_path)
        count += 1

    cap.release()
    return frames