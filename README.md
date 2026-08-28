# Deepfake Detection

A machine-learning application that classifies images and videos as `REAL` or `FAKE` using a convolutional neural network (CNN). The React frontend sends media to a Flask backend, which extracts frames and returns a prediction score.

## Features

- Image deepfake detection
- Video detection using sampled frames
- CNN training with real and fake image datasets
- Data augmentation and class balancing
- Stratified training and validation split
- React and Vite web interface

## Project Structure

```text
Deepfake-detection/
├── backend/
│   ├── app.py                 # Flask API
│   ├── multimodal.py          # Prediction aggregation
│   ├── utils.py               # Model loading and preprocessing
│   ├── video_utils.py         # Image/video frame extraction
│   ├── model/
│   │   └── train_multimodal.py # CNN training script
│   └── requirements.txt
├── dataset/
│   ├── fake/                  # Fake training images
│   └── real/                  # Real training images
├── frontend/                  # React/Vite application
├── uploads/                   # Runtime user uploads only
├── deepfake_model.h5          # Trained CNN model
└── README.md
```

## Requirements

- Windows, macOS, or Linux
- Python 3.10
- Node.js and npm
- TensorFlow-compatible Python environment

## Backend Setup

From the project root:

```powershell
.\venv310\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
```

If the included virtual environment is unavailable, create a new one:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
```

## Train the Model

Place labeled images in the following folders:

```text
dataset/
├── fake/
└── real/
```

Then run:

```powershell
.\venv310\Scripts\python.exe backend\model\train_multimodal.py `
  --dataset .\dataset `
  --epochs 30 `
  --batch_size 32 `
  --save_path .\deepfake_model.h5
```

The trainer uses an 80/20 stratified split, image augmentation, class weights, early stopping, and saves the best model to `deepfake_model.h5`.

## Run the Application

Open two terminals from the project root.

Terminal 1, start the backend:

```powershell
Set-Location backend
..\venv310\Scripts\python.exe app.py
```

The API runs at `http://127.0.0.1:5000`.

Terminal 2, start the frontend:

```powershell
Set-Location frontend
npm install
npm run dev
```

Open the frontend URL shown by Vite, normally `http://127.0.0.1:5173`.

## API

### `POST /detect`

Send an image or video using a multipart form field named `file`:

```powershell
curl.exe -X POST -F "file=@path\to\media.jpg" http://127.0.0.1:5000/detect
```

Example response:

```json
{
  "prediction": "REAL",
  "final_score": 0.82,
  "visual_score": 0.82,
  "temporal_score": 0.82,
  "frame_count": 1
}
```

A score closer to `1` indicates the model considers the media more likely to be real; a score closer to `0` indicates fake. The prediction threshold is `0.5`.

## Important Limitations

- Predictions are not guaranteed to be correct.
- Accuracy depends on the quality and diversity of the training data.
- Images from the same original video or person should not be split across training and validation sets when performing a rigorous evaluation.
- Add diverse, correctly labeled real and fake media to improve generalization.
- The Flask development server is intended for local use, not production deployment.

## Development Checks

```powershell
python -m py_compile backend\app.py backend\utils.py backend\model\train_multimodal.py
Set-Location frontend
npm run lint
npm run build
```
