# Plant Disease Detection

A Flask web application that uses deep learning to detect diseases in plant leaves.

## Features

- Upload plant leaf images
- AI-powered disease detection
- Confidence score for predictions
- Support for multiple plant types (Tomato, Potato, Pepper)

## Installation

1. Clone the repository:
```bash
git clone <your-repo-url>
cd Plant-Disease-Detection
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download the model file (`plant_disease_model.h5`) and place it in the root directory

## Usage

Run the Flask application:
```bash
python app.py
```

Visit `http://localhost:5000` in your browser.

## Project Structure

- `app.py` - Main Flask application
- `train.py` - Model training script
- `predict.py` - Prediction utilities
- `class_indices.json` - Class label mappings
- `templates/` - HTML templates
- `static/` - Static files and uploads

## Technologies

- Python
- Flask
- TensorFlow/Keras
- PIL (Pillow)
- NumPy
