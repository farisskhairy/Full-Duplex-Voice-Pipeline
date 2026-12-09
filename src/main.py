from fastapi import FastAPI
from src.api.websocket import router as audio_router

app = FastAPI(title="Full-Duplex Voice Pipeline")
app.include_router(audio_router)