from fastapi import APIRouter, WebSocket
from src.pipeline.session import VoiceSession

router = APIRouter()


@router.websocket("/ws/audio")
async def audio_stream_endpoint(websocket: WebSocket):
    session = VoiceSession(websocket)
    await session.start()