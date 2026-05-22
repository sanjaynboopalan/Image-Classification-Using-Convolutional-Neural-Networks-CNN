import os
import io
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf

app = FastAPI(title="CNN Image Classifier API")

# Allow CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods
    allow_headers=["*"],  # Allows all headers
)

# Global variable to hold the model
model = None

@app.on_event("startup")
async def load_model():
    global model
    model_path = os.path.join(os.path.dirname(__file__), 'mnist_cnn_model.keras')
    if os.path.exists(model_path):
        try:
            model = tf.keras.models.load_model(model_path)
            print(f"Model loaded successfully from {model_path}")
        except Exception as e:
            print(f"Error loading model: {e}")
    else:
        print(f"Warning: Model not found at {model_path}. Train the model first.")

@app.get("/")
def read_root():
    return {"message": "Welcome to the CNN Image Classifier API. Send POST requests to /predict with an image file."}

def preprocess_image(image_bytes):
    # Open image, convert to grayscale, resize to 28x28
    image = Image.open(io.BytesIO(image_bytes)).convert("L")
    image = image.resize((28, 28))
    
    # Convert to numpy array
    img_array = np.array(image)
    
    # Invert colors if necessary (MNIST has black background, white digits)
    # Most drawing apps or uploaded images might have white background, black digits
    # A simple heuristic: if the borders are light, invert the image.
    if np.mean(img_array) > 127:
        img_array = 255 - img_array
        
    # Normalize to [0, 1] as done in training
    img_array = img_array.astype('float32') / 255.0
    
    # Reshape for the model: (1, 28, 28, 1)
    img_array = img_array.reshape(1, 28, 28, 1)
    return img_array

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")
        
    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="File provided is not an image.")

    try:
        image_bytes = await file.read()
        processed_image = preprocess_image(image_bytes)
        
        # Make prediction
        predictions = model.predict(processed_image)
        predicted_class = int(np.argmax(predictions[0]))
        confidence = float(np.max(predictions[0]))
        
        # Return full probability distribution as well
        probabilities = predictions[0].tolist()
        
        return {
            "prediction": predicted_class,
            "confidence": confidence,
            "probabilities": probabilities
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
