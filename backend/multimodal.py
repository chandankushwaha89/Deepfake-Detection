import numpy as np
from utils import predict_frame, predict_sequence

def multimodal_predict(frames, video_path):
    if not frames:
        return {
            "visual_score": 0.0,
            "temporal_score": 0.0,
            "final_score": 0.0,
            "prediction": "UNKNOWN",
            "frame_count": 0,
        }

    frame_preds = [predict_frame(frame) for frame in frames]
    visual_score = float(np.mean(frame_preds))
    temporal_score = predict_sequence(frames)
    final_score = float((visual_score + temporal_score) / 2.0)
    label = "REAL" if final_score >= 0.5 else "FAKE"

    return {
        "visual_score": visual_score,
        "temporal_score": temporal_score,
        "final_score": final_score,
        "prediction": label,
        "frame_count": len(frame_preds),
    }