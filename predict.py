import tensorflow as tf
import numpy as np
from PIL import Image
import json

MODEL_PATH = "plant_disease_model.h5"
IMG_SIZE = (224, 224)

# Load model
model = tf.keras.models.load_model(MODEL_PATH)

# Load class_indices.json
with open("class_indices.json", "r") as f:
    class_indices = json.load(f)

# Convert dict → ordered list
CLASS_NAMES = [None] * len(class_indices)
for name, idx in class_indices.items():
    CLASS_NAMES[idx] = name

def preprocess_image(path):
    img = Image.open(path).convert("RGB")
    img = img.resize(IMG_SIZE)
    arr = np.array(img) / 255.0
    arr = np.expand_dims(arr, axis=0)
    return arr

def predict_image(path):
    arr = preprocess_image(path)
    preds = model.predict(arr)
    idx = int(np.argmax(preds))
    label = CLASS_NAMES[idx]
    confidence = float(np.max(preds)) * 100
    return label, confidence

# Ask user for path
if __name__ == "__main__":
    print("\n--------------------------------------")
    image_path = input(" Enter image path: ").strip()
    print("--------------------------------------")

    try:
        label, confidence = predict_image(image_path)

        print("\n--------------------------------------")
        print(f" Image Tested : {image_path}")
        print(f" Predicted Disease : {label}")
        print(f" Confidence       : {confidence:.2f}%")
        print("--------------------------------------\n")

    except Exception as e:
        print("\n❌ ERROR: Could not process the image.")
        print("DETAILS:", e)
        print("--------------------------------------\n")
