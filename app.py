from flask import Flask, render_template, request
import os
import json
import numpy as np
import tensorflow as tf
from PIL import Image

MODEL_PATH = 'plant_disease_model.h5'
UPLOAD_FOLDER = 'static/uploads'
IMG_SIZE = (224, 224)

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load model
model = tf.keras.models.load_model(MODEL_PATH)

# Load JSON
with open('class_indices.json', 'r') as f:
    class_indices = json.load(f)

# Convert dict to list in correct order
CLASS_NAMES = [None] * len(class_indices)
for name, idx in class_indices.items():
    CLASS_NAMES[idx] = name

def preprocess_image(path):
    img = Image.open(path).convert('RGB')
    img = img.resize(IMG_SIZE)
    arr = np.array(img) / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr

def predict_image(arr):
    preds = model.predict(arr)
    idx = int(np.argmax(preds))
    label = CLASS_NAMES[idx]
    confidence = float(np.max(preds)) * 100
    return label, round(confidence, 2)

app = Flask(__name__)

@app.route('/', methods=['GET','POST'])
def index():
    if request.method == 'POST':
        file = request.files.get('file')

        if not file:
            return render_template('index.html', result=None)

        filename = file.filename
        path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(path)

        arr = preprocess_image(path)
        label, conf = predict_image(arr)

        # FIXED: Send dictionary instead of strings
        result = {
            "label": label,
            "confidence": conf
        }

        return render_template('index.html', result=result, filename=filename)

    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)
