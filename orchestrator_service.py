import os
import requests
import cv2
import numpy as np
import logging
from flask import Flask, request, jsonify
from werkzeug.utils import secure_filename
from uuid import uuid4
import json
from collections import Counter
import time 

UPLOAD_FOLDER = 'uploads'
STATIC_FOLDER = 'static'
DETECTION_SERVICE_URL = 'http://127.0.0.1:5001'
BRAND_GROUPING_SERVICE_URL = 'http://127.0.0.1:5002'

# --- Logging Setup ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

app = Flask(__name__, static_folder=STATIC_FOLDER)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Create necessary directories
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(STATIC_FOLDER, exist_ok=True)

def draw_results_with_brands(image_path: str, detections: list, request_id: str) -> str:
    # This function remains the same as before
    try:
        image = cv2.imread(image_path)
        if image is None:
            logger.error(f"[{request_id}] Failed to read image for drawing: {image_path}")
            return ""

        brand_groups = sorted(list(set(d.get('brand_group', 'unknown') for d in detections)))
        colors = {}
        if brand_groups:
            for i, group in enumerate(brand_groups):
                hue = int((i * (180 / len(brand_groups))) % 180)
                colors[group] = [int(c) for c in cv2.cvtColor(np.uint8([[[hue, 255, 200]]]), cv2.COLOR_HSV2BGR)[0][0]]
        
        default_color = (0, 0, 255)

        for det in detections:
            box = det.get('box')
            if not box:
                continue

            x1, y1, x2, y2 = map(int, box)
            label = det.get('label', 'N/A')
            brand_group = det.get('brand_group', 'unknown')
            color = colors.get(brand_group, default_color)

            cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
            text = f"{label} | Group: {brand_group}"
            (text_width, text_height), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(image, (x1, y1 - text_height - baseline - 5), (x1 + text_width, y1), color, -1)
            cv2.putText(image, text, (x1, y1 - baseline - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        output_filename = f"result_{os.path.basename(image_path)}"
        output_path = os.path.join(app.static_folder, output_filename)
        cv2.imwrite(output_path, image)
        
        logger.info(f"[{request_id}] Saved annotated image to {output_path}")
        return output_filename

    except Exception as e:
        logger.error(f"[{request_id}] Error in drawing results: {e}", exc_info=True)
        return ""

@app.route('/', methods=['GET'])
def index():
    # Unchanged
    return jsonify({
        "service": "Product Recognition Orchestrator", "status": "healthy",
        "docs": "Send a POST request to /predict with an image file.",
        "health_check": "GET /health for detailed microservice status."
    })

@app.route('/health', methods=['GET'])
def health():
    # Unchanged
    services_status = {}
    service_urls = {"detection": DETECTION_SERVICE_URL, "brand_grouping": BRAND_GROUPING_SERVICE_URL}
    for name, url in service_urls.items():
        try:
            response = requests.get(f"{url}/health", timeout=5)
            services_status[name] = response.json() if response.status_code == 200 else {"status": "unhealthy"}
        except requests.RequestException:
            services_status[name] = {"status": "unreachable"}
    return jsonify({"orchestrator_status": "healthy", "services": services_status})

@app.route('/predict', methods=['POST'])
def predict():
    request_id = str(uuid4())
    logger.info(f"[{request_id}] New prediction request received")

    if 'file' not in request.files:
        return jsonify({"error": "No image file provided in the 'file' field"}), 400

    file = request.files['file']
    if not file or file.filename == '':
        return jsonify({"error": "No file selected"}), 400
    
    similarity_threshold = float(request.form.get('similarity_threshold', 0.6))
    detection_duration_ms = 0
    grouping_duration_ms = 0

    try:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], f"{request_id}_{filename}")
        file.save(filepath)

        # --- Step 1: Call Detection Service (with timing) ---
        start_time = time.time()
        with open(filepath, 'rb') as f:
            detection_response = requests.post(f"{DETECTION_SERVICE_URL}/detect", files={'file': (filename, f, 'image/jpeg')}, timeout=30)
            detection_response.raise_for_status()
        detection_duration_ms = (time.time() - start_time) * 1000
        detections = detection_response.json().get('detections', [])

        if not detections:
            return jsonify({"message": "No products were detected in the image.", "detections": []})

        # --- Step 2: Call Brand Grouping Service (with timing) ---
        start_time = time.time()
        with open(filepath, 'rb') as f:
            form_data = {'detections': json.dumps(detections), 'similarity_threshold': similarity_threshold}
            grouping_response = requests.post(
                f"{BRAND_GROUPING_SERVICE_URL}/group-products",
                files={'file': (filename, f, 'image/jpeg')}, data=form_data, timeout=45)
            grouping_response.raise_for_status()
        grouping_duration_ms = (time.time() - start_time) * 1000
        grouping_data = grouping_response.json()
        enriched_detections = grouping_data.get('detections', detections)

        # --- Step 3: Generate Annotated Image ---
        output_filename = draw_results_with_brands(filepath, enriched_detections, request_id)
        if not output_filename:
            return jsonify({"error": "Failed to generate the result image"}), 500

        # --- Step 4: Prepare and Return Final Response ---
        group_distribution = Counter(d.get('brand_group', 'unknown') for d in enriched_detections)
        response = {
            "request_id": request_id,
            "detections": enriched_detections,
            "image_url": f"/static/{output_filename}",
            "summary": {
                "total_detections": len(enriched_detections),
                "brand_groups_found": len(group_distribution),
                "group_distribution": dict(group_distribution)
            },
            # NEW: Added performance metrics to the response
            "performance": {
                "detection_service_ms": detection_duration_ms,
                "grouping_service_ms": grouping_duration_ms
            }
        }
        
        logger.info(f"[{request_id}] Pipeline completed successfully.")
        return jsonify(response)

    except requests.RequestException as e:
        logger.error(f"[{request_id}] A microservice call failed: {e}", exc_info=True)
        return jsonify({"error": f"Service communication error: {e}"}), 503
    except Exception as e:
        logger.error(f"[{request_id}] An unexpected error occurred in the pipeline: {e}", exc_info=True)
        return jsonify({"error": f"An internal processing error occurred: {e}"}), 500
    finally:
        if 'filepath' in locals() and os.path.exists(filepath):
            os.remove(filepath)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False)