# FLask and Cloudinary imports
from flask import Flask, request, jsonify
import cloudinary
import cloudinary.uploader
import cloudinary.utils
import os
import time
from flask_cors import CORS
from dotenv import load_dotenv
import firebase_admin
from firebase_admin import credentials, firestore

# Image and text processing imports
import numpy as np
import urllib.request
import cv2
from keras.applications import MobileNetV2
from keras.applications.mobilenet_v2 import preprocess_input
from keras.preprocessing import image
from keras.models import Model, load_model
from keras.layers import Dense, Input, Lambda
from keras import backend as K
from skimage.metrics import structural_similarity as ssim
import requests
from fuzzywuzzy import fuzz
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity as cosine_sim_text
import json, tempfile

creds_json = os.getenv("FIREBASE_CREDENTIALS_JSON")
if creds_json:
    creds_dict = json.loads(creds_json)
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
        json.dump(creds_dict, f)
        cred = credentials.Certificate(f.name)
else:
    cred = credentials.Certificate("serviceAccountKey.json")
# ------------------------------
#  ENV & FLASK SETUP
# ------------------------------
load_dotenv()
app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": "*"}}, supports_credentials=True)

cloudinary.config(
    cloud_name=os.getenv("CLOUD_NAME"),
    api_key=os.getenv("API_KEY"),
    api_secret=os.getenv("API_SECRET"),
    secure=True
)
cred = credentials.Certificate(r"C:\lost_and_found\serviceAccountKey.json")
firebase_admin.initialize_app(cred)
db = firestore.client()

@app.route("/")
def home():
    return jsonify({"message": "✅ Flask server running successfully!"})


# ------------------------------
#  CLOUDINARY SIGNATURE
# ------------------------------
@app.route("/generate_signature", methods=["GET"])
def generate_signature():
    try:
        folder = request.args.get("folder")
        if not folder:
            return jsonify({"error": "Missing folder parameter"}), 400

        folder = folder.strip("/")
        timestamp = int(time.time())
        params_to_sign = {"timestamp": timestamp, "folder": folder}
        signature = cloudinary.utils.api_sign_request(params_to_sign, os.getenv("API_SECRET"))

        print(f"📦 Signature generated for folder: {folder}")

        return jsonify({
            "timestamp": timestamp,
            "signature": signature,
            "api_key": os.getenv("API_KEY"),
            "cloud_name": os.getenv("CLOUD_NAME"),
            "folder": folder
        })
    except Exception as e:
        print(f"❌ Signature error: {e}")
        return jsonify({"error": str(e)}), 500


# ------------------------------
#  FILE UPLOAD ENDPOINT
# ------------------------------
@app.route("/upload", methods=["POST", "OPTIONS"])
def upload_image():
    if request.method == "OPTIONS":
        return jsonify({"message": "CORS preflight OK"}), 200

    try:
        if "file" not in request.files:
            return jsonify({"error": "No file found"}), 400

        folder = request.form.get("folder")
        if not folder:
            return jsonify({"error": "Missing folder parameter"}), 400

        folder = folder.strip("/")
        file_to_upload = request.files["file"]

        print(f"📂 Uploading file to Cloudinary folder: {folder}")

        upload_result = cloudinary.uploader.upload(
            file_to_upload,
            folder=folder,
            resource_type="image"
        )

        print(f"✅ Uploaded successfully to: {upload_result.get('secure_url')}")

        return jsonify({
            "secure_url": upload_result.get("secure_url"),
            "public_id": upload_result.get("public_id"),
            "folder": folder
        })

    except Exception as e:
        print(f"❌ Upload error: {e}")
        return jsonify({"error": str(e)}), 500


# ==============================
#  IMAGE ANALYSIS SECTION
# ==============================
MODEL_PATH = os.getenv("MODEL_PATH", "models/best_siamese_model.h5")
try:
    siamese_model = load_model(MODEL_PATH)
    print(f"✅ Loaded trained Siamese model from: {MODEL_PATH}")
except Exception as e:
    print(f"⚠️ Warning: Could not load model from {MODEL_PATH}. Rebuilding a new model instead. ({e})")
    base_model = MobileNetV2(weights='imagenet', include_top=False, pooling='avg')

    def build_siamese_network():
        input_a = Input(shape=(224, 224, 3))
        input_b = Input(shape=(224, 224, 3))
        feature_extractor = base_model
        encoded_a = feature_extractor(input_a)
        encoded_b = feature_extractor(input_b)
        distance = Lambda(lambda tensors: K.abs(tensors[0] - tensors[1]))([encoded_a, encoded_b])
        output = Dense(1, activation='sigmoid')(distance)
        model = Model(inputs=[input_a, input_b], outputs=output)
        model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
        return model

    siamese_model = build_siamese_network()


# ----------------------------------------
# PRE-PROCESSING STAGE
# ----------------------------------------
def preprocess_image_from_url(img_url):
    """Downloads, denoises, resizes, and normalizes the image (no drastic augmentations)."""
    try:
        resp = urllib.request.urlopen(img_url)
        img_array = np.asarray(bytearray(resp.read()), dtype=np.uint8)
        img = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

        if img is None:
            raise ValueError("Unable to decode image (possibly invalid or empty).")

        # Denoise and resize (no random rotations or brightness modifications)
        img = cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (224, 224))

        x = image.img_to_array(img)
        x = np.expand_dims(x, axis=0)
        x = preprocess_input(x)
        return x, img

    except Exception as e:
        print(f"⚠️ Image fetch error for URL: {img_url}\n   → {e}")
        raise ValueError(f"Invalid or unreachable image URL: {img_url}")

# ----------------------------------------
# COLOR HISTOGRAM SIMILARITY (SAFE VERSION)
# ----------------------------------------
def color_hist_sim(imgA, imgB):
    """Computes color histogram similarity with NaN-safe normalization."""
    hsvA = cv2.cvtColor(imgA, cv2.COLOR_RGB2HSV)
    hsvB = cv2.cvtColor(imgB, cv2.COLOR_RGB2HSV)

    histA = cv2.calcHist([hsvA], [0, 1, 2], None, [8, 8, 8],
                         [0, 180, 0, 256, 0, 256])
    histB = cv2.calcHist([hsvB], [0, 1, 2], None, [8, 8, 8],
                         [0, 180, 0, 256, 0, 256])

    # Safe normalization (avoid divide-by-zero)
    if cv2.norm(histA) != 0:
        cv2.normalize(histA, histA)
    if cv2.norm(histB) != 0:
        cv2.normalize(histB, histB)

    color_score = cv2.compareHist(histA, histB, cv2.HISTCMP_CORREL)

    # Replace NaN or inf with 0.0
    if np.isnan(color_score) or np.isinf(color_score):
        color_score = 0.0

    return color_score

# ----------------------------------------
# POST-PROCESSING STAGE
# ----------------------------------------
def calculate_similarity(lost_url, found_url):
    """Extracts features and computes deep, structural, and color similarity."""
    x1, img1 = preprocess_image_from_url(lost_url)
    x2, img2 = preprocess_image_from_url(found_url)

    # Predict similarity using Siamese model
    prediction = siamese_model.predict([x1, x2])[0][0]
    boost_factor = 1.1  
    prediction = min(prediction * boost_factor, 1.0)
    cosine_sim = float(prediction)

    # Structural similarity (grayscale)
    gray1 = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY)
    structural_sim, _ = ssim(gray1, gray2, full=True)

    # Color histogram similarity (safe)
    color_sim = color_hist_sim(img1, img2)
    # Weighted final score
    final_score = (cosine_sim * 0.7 + structural_sim * 0.15 + color_sim * 0.15) * 100

    return {
        "similarity_percentage": round(final_score, 2),
        "cosine_similarity": round(cosine_sim, 3),
        "ssim_score": round(structural_sim, 3),
        "color_similarity": round(float(color_sim), 3)
    }


# ----------------------------------------
#  Text Similarity
# ----------------------------------------
def simple_text_similarity(text1, text2):
    """Fuzzy string match for short keywords (color, brand, etc.)"""
    if not text1 or not text2:
        return 0
    return fuzz.ratio(text1.lower(), text2.lower())

def description_similarity(desc1, desc2):
    """TF-IDF cosine similarity for longer text"""
    if not desc1 or not desc2:
        return 0

    vectorizer = TfidfVectorizer().fit([desc1, desc2])
    tfidf = vectorizer.transform([desc1, desc2])
    score = cosine_sim_text(tfidf[0:1], tfidf[1:2])[0][0]
    return float(score * 100)

def combined_similarity(sim_dict, text_sims, weights=None):
    """
    Combine image similarity and multiple text similarities into a final score.
    sim_dict: output from calculate_similarity
    text_sims: dict of text similarity scores
    weights: optional dict with weights for image and each text field
    """
    if weights is None:
        weights = {
            "image": 0.9,
            "color": 0.025,
            "brand": 0.025,
            "description": 0.025,
            "location": 0.025
        }

    final_score = (
        sim_dict["similarity_percentage"] * weights["image"] +
        text_sims.get("color", 0) * weights["color"] +
        text_sims.get("brand", 0) * weights["brand"] +
        text_sims.get("description", 0) * weights["description"] +
        text_sims.get("location", 0) * weights["location"]
    )
    return round(final_score, 2)

# ----------------------------------------
#  MAIN ENDPOINT: CATEGORY COMPARISON
# ----------------------------------------
@app.route("/compare_category", methods=["POST"])
def compare_category():
    """
    Compare one image against all opposite-type items in Firebase 
    (e.g., lost → found, found → lost) with the same category.
    Returns top 5 matches by similarity.
    """
    try:
        data = request.json
        image_url = data.get("image_url")
        category = data.get("category")
        item_type = data.get("type", "").lower().replace("_items", "")  # "lost" or "found"

        if not image_url or not category or not item_type:
            return jsonify({"error": "Missing parameters"}), 400

        opposite_type = "found" if item_type == "lost" else "lost"
        # Fetch opposite-type items with same category
        collection_name = f"{opposite_type}_items"
        docs = db.collection(collection_name).where("category", "==", category).stream()

        results = []
        for doc in docs:
            item = doc.to_dict()
            if "image_url" in item:
                text_location_sim = simple_text_similarity(item.get("location_found", ""), data.get("location", ""))
                text_color_sim = simple_text_similarity(item.get("color", ""), data.get("color", ""))
                text_brand_sim = simple_text_similarity(item.get("brand_model", ""), data.get("brand_model", ""))
                text_desc_sim = description_similarity(item.get("description", ""), data.get("description", ""))

                sim_dict = calculate_similarity(image_url, item["image_url"])

                text_sims = {
                    "color": text_color_sim,
                    "brand": text_brand_sim,
                    "description": text_desc_sim,
                    "location": text_location_sim
                }

                final_score = combined_similarity(sim_dict, text_sims)
                
                results.append({
                    "id": doc.id,
                    "image_url": item["image_url"],
                    "post": item,
                    "similarity": final_score,
                    "details": {**sim_dict, "text_sims": text_sims}
                })

        top_5 = sorted(results, key=lambda x: x["similarity"], reverse=True)[:5]
        return jsonify({"status": "success", "results": top_5})

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

# ------------------------------
#  SERVER RUNNER
# ------------------------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
