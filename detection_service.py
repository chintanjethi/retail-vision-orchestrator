import logging
import torch
from flask import Flask, request, jsonify
from ultralytics import YOLO
import cv2
import numpy as np


# --- Configuration ---
MODEL_PATH = 'best.pt'


# --- Logging Setup ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


# --- Model Loading ---
device = 'cuda' if torch.cuda.is_available() else 'cpu'
logger.info(f"Detection Service: Using device '{device}'.")


model = None
class_names = {}
try:
    logger.info(f"Loading YOLO model from '{MODEL_PATH}'...")
    model = YOLO(MODEL_PATH)
    model.to(device)
    class_names = model.names
    logger.info(f"Model loaded successfully. Classes: {list(class_names.values())}")
except Exception as e:
    logger.critical(f"FATAL: Could not load model from '{MODEL_PATH}'. Error: {e}")


# --- Flask App ---
app = Flask(__name__)


@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        "service": "Product Detection Service",
        "status": "healthy",
        "model_loaded": model is not None,
        "device": device,
        "classes": list(class_names.values()) if class_names else []
    })


@app.route('/detect', methods=['POST'])
def detect():
    """Detect products in uploaded image"""
    logger.info("Received detection request")

    if not model:
        logger.error("Model not loaded")
        return jsonify({"error": "Model not available"}), 500

    if 'file' not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No file selected"}), 400

    try:
        # Read and decode image
        image_bytes = file.read()
        nparr = np.frombuffer(image_bytes, np.uint8)
        image_np = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if image_np is None:
            return jsonify({"error": "Invalid image file"}), 400

        # Run inference
        logger.info("Running YOLO inference...")
        results = model(image_np, conf=0.5, device=device)

        detections = []
        if results and len(results) > 0:
            result = results[0]
            for box in result.boxes:
                x1, y1, x2, y2 = map(float, box.xyxy[0].tolist())
                confidence = float(box.conf[0].item())
                cls_id = int(box.cls[0].item())
                label = class_names.get(cls_id, 'unknown')

                detections.append({
                    "box": [x1, y1, x2, y2],
                    "label": label,
                    "confidence": confidence,
                    "class_id": cls_id
                })

        logger.info(f"Detected {len(detections)} products")
        return jsonify({
            "detections": detections,
            "image_shape": image_np.shape,
            "total_detections": len(detections)
        })

    except Exception as e:
        logger.error(f"Detection failed: {e}")
        return jsonify({"error": "Detection processing failed"}), 500


if __name__ == '__main__':
    logger.info("Starting Detection Service on port 5001...")
    app.run(host='0.0.0.0', port=5001, debug=False)