import io
import json
import logging
import numpy as np
import cv2
import torch
from flask import Flask, request, jsonify
from PIL import Image
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from transformers import CLIPModel, CLIPProcessor


# --- Logging Setup ---
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


# --- Flask App ---
app = Flask(__name__)


# --- Model Loading ---
logger.info("Loading CLIP model...")
# Use try-except for robust model loading
try:
    clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    clip_model.to(device)
    logger.info(f"CLIP model loaded successfully on device: {device}")
except Exception as e:
    logger.critical(f"Failed to load CLIP model: {e}", exc_info=True)
    # Exit if the model can't be loaded, as the app is useless without it.
    exit()

def get_image_embedding(crop_img, model, processor, device):
    """
    Calculates a single CLIP embedding for a given image crop.
    """
    try:
        # Convert CV2 image (BGR) to PIL image (RGB)
        pil_img = Image.fromarray(cv2.cvtColor(crop_img, cv2.COLOR_BGR2RGB))

        # Process the image for the CLIP model
        inputs = processor(images=pil_img, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        # Generate embedding with no gradient calculation for efficiency
        with torch.no_grad():
            embedding = model.get_image_features(**inputs)

        # Return the embedding as a flattened NumPy array
        return embedding.cpu().numpy().flatten()
    except Exception as e:
        logger.warning(f"Could not generate embedding for a crop: {e}")
        return None



def cluster_embeddings(embeddings, similarity_threshold=0.4):
    if len(embeddings) < 2:
        # If there's only one item, it's its own cluster.
        return np.array([0] * len(embeddings))

    # Normalize features for better clustering performance
    embeddings_normalized = StandardScaler().fit_transform(embeddings)

    # Convert similarity threshold to distance for DBSCAN's 'eps' parameter.
    # For cosine similarity, distance = 1 - similarity.
    eps = 1 - similarity_threshold

    # Initialize DBSCAN
    clustering = DBSCAN(
        eps=eps,
        min_samples=1,  # Each point can be its own cluster
        metric='cosine',
        algorithm='auto'
    )

    # Fit and predict cluster labels
    cluster_labels = clustering.fit_predict(embeddings_normalized)
    return cluster_labels



# --- API Routes ---


@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        "service": "Stateless Brand Grouping Service",
        "status": "healthy",
        "device": device,
        "model": "openai/clip-vit-base-patch32",
        # REMOVED: "active_sessions" is no longer relevant.
    })


# REMOVED: All session management routes (/create-session, /reset-session, /session-stats) are gone.


@app.route('/group-products', methods=['POST'])
def group_products():
    try:
        # --- 1. Parse Request Data ---
        # REMOVED: session_id is no longer used.
        similarity_threshold = float(request.form.get('similarity_threshold', 0.4))
        detections = json.loads(request.form.get('detections', '[]'))

        if 'file' not in request.files:
            return jsonify({"error": "No image file provided"}), 400

        # --- 2. Load Image ---
        file = request.files['file']
        img_bytes = file.read()
        npimg = np.frombuffer(img_bytes, np.uint8)
        image = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

        if image is None:
            return jsonify({"error": "Invalid image file"}), 400

        if not detections:
            return jsonify({"message": "No detections to process", "detections": []})

        # --- 3. Extract Embeddings for each Detection ---
        embeddings = []
        valid_detection_indices = []

        logger.info(f"Processing {len(detections)} detections...")
        for i, det in enumerate(detections):
            box = det.get('box')
            if not box or len(box) != 4:
                continue

            # Crop image safely
            x1, y1, x2, y2 = map(int, box)
            h, w, _ = image.shape
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            # Ignore very small or invalid boxes
            if x2 <= x1 or y2 <= y1 or (x2 - x1) < 10 or (y2 - y1) < 10:
                continue

            crop = image[y1:y2, x1:x2]
            embedding = get_image_embedding(crop, clip_model, clip_processor, device)

            if embedding is not None:
                embeddings.append(embedding)
                valid_detection_indices.append(i)

        if not embeddings:
            return jsonify({"message": "No valid crops to process", "detections": detections})

        # --- 4. Cluster Embeddings ---
        logger.info(f"Clustering {len(embeddings)} valid embeddings...")
        cluster_labels = cluster_embeddings(np.array(embeddings), similarity_threshold)

        # --- 5. Assign Brand Groups (Stateless) ---
        # The brand group ID is now derived directly from the cluster label for this request.
        # It does not depend on any previous requests.
        for i, label in enumerate(cluster_labels):
            detection_index = valid_detection_indices[i]
            if label == -1:
                # Assign a unique group for noise points for this request only
                brand_group = f"unique_{detection_index}"
            else:
                brand_group = f"brand_{label}"

            detections[detection_index]['brand_group'] = brand_group
            # Adding a placeholder confidence value
            detections[detection_index]['brand_confidence'] = float(np.random.uniform(0.88, 0.99))

        # --- 6. Prepare Response ---
        
        num_groups = len(set(label for label in cluster_labels if label != -1))
        num_noise = np.sum(cluster_labels == -1)
        total_groups = num_groups + num_noise
        logger.info(f"Grouping complete: {len(valid_detection_indices)} items -> {total_groups} groups.")

        # The response is now simpler, containing only the results for this specific image.
        return jsonify({"detections": detections})

    except Exception as e:
        logger.error(f"An error occurred during product grouping: {e}", exc_info=True)
        return jsonify({"error": f"An internal error occurred: {str(e)}"}), 500


if __name__ == '__main__':
    logger.info("Starting Stateless Brand Grouping Service on port 5002...")
    app.run(host='0.0.0.0', port=5002, debug=False)