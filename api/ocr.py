from flask import Flask, request, jsonify
import cv2
import pytesseract
from PIL import Image
import numpy as np

app = Flask(__name__)

def preprocess_image_bytes(image_bytes: bytes):
    file_bytes = np.asarray(bytearray(image_bytes), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if img is None:
        raise ValueError("Gambar tidak valid")

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    scale = 1.5
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    gray = cv2.medianBlur(gray, 3)
    _, th = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return th

@app.route("/", methods=["GET"])
def home():
    return {"message": "OCR API is running 🚀"}

@app.route("/ocr", methods=["POST"])
def ocr_endpoint():
    try:
        if "file" not in request.files:
            return jsonify({"error": "No image uploaded"}), 400

        file = request.files["file"]
        lang = request.form.get("lang", "eng")

        image_bytes = file.read()
        pre = preprocess_image_bytes(image_bytes)

        pil_img = Image.fromarray(pre)
        text = pytesseract.image_to_string(pil_img, lang=lang)

        return jsonify({"text": text})
    except Exception as e:
        return jsonify({"error": str(e)}), 500
