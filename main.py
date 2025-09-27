from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware # <-- 1. ADD THIS IMPORT
import joblib
import os

# --- Pydantic Model ---
class PredictionFeatures(BaseModel):
    features: list

# Load model
gbr = joblib.load("gbr.model.pkl")

# API Key
API_KEY = os.getenv("API_KEY", "your-secret-key")

app = FastAPI(title="Crop Yield Prediction API")

# --- 2. ADD THE CORS MIDDLEWARE BLOCK ---
# This is required to fix the "Failed to fetch" error.
origins = ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {"message": "Welcome to Crop Yield Prediction API!"}

@app.post("/predict")
def predict(payload: PredictionFeatures, x_api_key: str = Header(None)):
    # Check API Key
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized")

    # Access the features list via payload.features
    prediction = gbr.predict([payload.features])

    return {"prediction": float(prediction[0])}
