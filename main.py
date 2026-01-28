import io
import pickle
import os
import numpy as np
from PIL import Image , ImageOps
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
# 1. Get the directory where main.py actually lives
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 2. Combine that with the filename
model_path = os.path.join(BASE_DIR, "mnist_random_forest.pkl")
with open(model_path, "rb") as f:
    model = pickle.load(f)

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/predict/")
async def predict_image(file: UploadFile = File(...)):
    content = await file.read()
    image = Image.open(io.BytesIO(content)).convert("L")
    image = ImageOps.invert(image)
    image = image.resize(size=(28, 28))
    image_array = np.array(image).reshape(1, -1) 
    prediction = model.predict(image_array)
    predicted_class = int(prediction[0])
    confidence = float(np.max(model.predict_proba(image_array)))

    return {"predicted_class": int(predicted_class), "confidence": confidence}