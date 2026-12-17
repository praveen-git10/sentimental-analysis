
from contextlib import asynccontextmanager
from pathlib import Path
import re
import pickle

import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import load_model

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field


# --------------------------------------------------
# 1. Project paths and constants
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

model_path = BASE_DIR / "Artifacts" / "BiGRU_model.keras"
tokenizer_path = BASE_DIR / "Artifacts" / "tokenizer.pkl"
static_path = BASE_DIR / "static"

max_sequence_length = 50

emotion_labels = [
    "sadness", "joy", "love",
    "anger", "fear", "surprise"
]

EMOTION_EMOJIS = {
    "sadness": "😢",
    "joy": "😄",
    "love": "❤️",
    "anger": "😠",
    "fear": "😨",
    "surprise": "😲",
}

dl_model = {}


# --------------------------------------------------
# 2. Lifespan: Load model and tokenizer
# --------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Loading model and tokenizer...")

    dl_model["BiGRU"] = load_model(model_path)

    with open(tokenizer_path, "rb") as file:
        dl_model["tokenizer"] = pickle.load(file)

    print("Model and tokenizer loaded successfully!")

    yield

    dl_model.clear()
    print("Model resources released.")


# --------------------------------------------------
# 3. Initialize FastAPI
# --------------------------------------------------

app = FastAPI(
    title="Emotion Detection API",
    description="Emotion detection using BiGRU deep learning model",
    version="1.0",
    lifespan=lifespan
)


# --------------------------------------------------
# 4. CORS configuration
# --------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)


# --------------------------------------------------
# 5. Static files
# --------------------------------------------------

app.mount(
    "/static",
    StaticFiles(directory=str(static_path)),
    name="static"
)


# --------------------------------------------------
# 6. Text preprocessing
# --------------------------------------------------

def preprocess_text(text: str) -> str:

    text = text.lower()
    text = re.sub(r"'", "", text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text


# --------------------------------------------------
# 7. Pydantic request and response models
# --------------------------------------------------

class TextInput(BaseModel):

    text: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="The sentence to analyze",
        json_schema_extra={
            "example": "I feel so happy and excited"
        }
    )


class PredictionResponse(BaseModel):

    text: str
    predicted_emotion: str
    confidence: float
    all_probabilities: dict[str, float]
    emoji: str


class HealthResponse(BaseModel):

    status: str
    model_loaded: bool


# --------------------------------------------------
# 8. Home route
# --------------------------------------------------

@app.get("/", include_in_schema=False)
def server_ui():

    return FileResponse(static_path / "index.html")


# --------------------------------------------------
# 9. Health check
# --------------------------------------------------

@app.get("/health", response_model=HealthResponse)
def health_check():

    return HealthResponse(
        status="server is running",
        model_loaded=(
            dl_model.get("BiGRU") is not None
            and dl_model.get("tokenizer") is not None
        )
    )


# --------------------------------------------------
# 10. Emotion prediction
# --------------------------------------------------

@app.post("/predict", response_model=PredictionResponse)
def predict_emotion(text_input: TextInput):

    BiGRU_model = dl_model.get("BiGRU")
    tokenizer_model = dl_model.get("tokenizer")

    if BiGRU_model is None or tokenizer_model is None:

        raise HTTPException(
            status_code=503,
            detail="Model is not loaded yet. Please try later."
        )

    cleaned_text = preprocess_text(text_input.text)

    if not cleaned_text:
        raise HTTPException(
            status_code=400,
            detail="Please enter valid text."
        )

    # Convert text into numerical sequences
    tokenized_text = tokenizer_model.texts_to_sequences(
        [cleaned_text]
    )

    # Apply padding
    padded_sequence = pad_sequences(
        tokenized_text,
        maxlen=max_sequence_length,
        padding="post",
        truncating="post"
    )

    # Model prediction
    probabilities = BiGRU_model.predict(
        padded_sequence,
        verbose=0
    )[0]

    # Find highest probability emotion
    top_emotion_index = int(np.argmax(probabilities))

    predicted_emotion = emotion_labels[top_emotion_index]

    all_probabilities = {
        label: float(prob)
        for label, prob in zip(emotion_labels, probabilities)
    }

    return PredictionResponse(
        text=text_input.text,
        predicted_emotion=predicted_emotion,
        confidence=float(probabilities[top_emotion_index]),
        all_probabilities=all_probabilities,
        emoji=EMOTION_EMOJIS[predicted_emotion]
    )
