from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename
import os
import tempfile
import shutil
import traceback

from video_utils import extract_frames
from multimodal import multimodal_predict

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.dirname(__file__)), "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route("/detect", methods=["POST"])
def detect():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"})

    file = request.files["file"]
    filename = secure_filename(file.filename or "")
    if not filename:
        return jsonify({"error": "A valid filename is required."}), 400

    file_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(file_path)

    temp_dir = tempfile.mkdtemp(prefix="deepfake_frames_")
    try:
        frames = extract_frames(file_path, output_folder=temp_dir)
        if not frames:
            return jsonify({"error": "Uploaded file could not be read.", "file": filename}), 400

        result = multimodal_predict(frames, file_path)
        return jsonify(result)
    except Exception as exc:
        app.logger.error("Error processing upload: %s", traceback.format_exc())
        return jsonify({"error": "Unable to process the file.", "details": str(exc)}), 500
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)

if __name__ == "__main__":
    app.run(debug=True)