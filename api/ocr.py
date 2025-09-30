# app.py
from flask import Flask, request, jsonify
import cv2
import pytesseract
from PIL import Image
import numpy as np
import os

# Set path ke binary Tesseract statis di folder bin/
pytesseract.pytesseract.tesseract_cmd = os.path.join(os.getcwd(), "bin/tesseract")

# Set path ke folder tessdata yang berisi file .traineddata
os.environ["TESSDATA_PREFIX"] = os.path.join(os.getcwd(), "bin/tessdata")

app = Flask(__name__)

def preprocess_image_bytes(image_bytes: bytes):
    """
    Preprocess image: decode, grayscale, resize, denoise, threshold.
    """
    # Baca file bytes menjadi numpy array
    file_bytes = np.asarray(bytearray(image_bytes), dtype=np.uint8)
    img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if img is None:
        raise ValueError("Gambar tidak valid")

    # Konversi ke grayscale
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Resize sedikit agar teks lebih jelas
    scale = 1.5
    gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)

    # Denoise & thresholding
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
        lang = request.form.get("lang", "eng")  # default bahasa Inggris

        # Baca bytes dan preprocess
        image_bytes = file.read()
        pre = preprocess_image_bytes(image_bytes)

        # Convert numpy array → PIL image
        pil_img = Image.fromarray(pre)

        # Jalankan OCR
        text = pytesseract.image_to_string(pil_img, lang=lang)

        return jsonify({"text": text})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

# Penting untuk Vercel / deployment serverless:
# Jangan pakai app.run()
# if __name__ == "__main__":
#     app.run(debug=True)
