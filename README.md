# MNIST Digit Classifier API

A simple FastAPI application that classifies handwritten digits (0-9) using a Random Forest model trained on the MNIST dataset.

## Features

- REST API endpoint for digit prediction
- Web interface for easy testing
- Pre-trained Random Forest model
- Image preprocessing and prediction

## Files

- `main.py` - FastAPI application with prediction endpoint
- `train_model.py` - Script to train the Random Forest model
- `index.html` - Simple web interface for testing
- `mnist_random_forest.pkl` - Pre-trained model file

## Installation

1. Install required dependencies:
```bash
pip install fastapi uvicorn scikit-learn pillow numpy
```

2. Train the model (optional - model is already included):
```bash
python train_model.py
```

## Usage

1. Start the FastAPI server:
```bash
uvicorn main:app --reload
```

2. Open your browser and go to:
   - API docs: http://127.0.0.1:8000/docs
   - Web interface: Open `index.html` in your browser

3. Upload an image of a handwritten digit and get predictions

## API Endpoint

**POST** `/predict/`

- **Input**: Image file (PNG, JPG, etc.)
- **Output**: JSON with predicted digit class and confidence score

Example response:
```json
{
  "predicted_class": 7,
  "confidence": 0.85
}
```

## Model Performance

The Random Forest classifier achieves good accuracy on the MNIST test set. The model automatically preprocesses uploaded images by:
- Converting to grayscale
- Inverting colors (white background, black digits)
- Resizing to 28x28 pixels
- Flattening for model input