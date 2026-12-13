import numpy as np
from faster_whisper import WhisperModel


class WhisperSTT:
    _shared_model: WhisperModel | None = None

    def __init__(
        self,
        model_size: str = "base.en",
        device: str = "cpu",
        compute_type: str = "int8",
    ):
        if WhisperSTT._shared_model is None:
            WhisperSTT._shared_model = WhisperModel(
                model_size,
                device=device,
                compute_type=compute_type,
            )
        self.model = WhisperSTT._shared_model

    def transcribe(self, pcm_bytes: bytes) -> str:
        """Converts raw 16kHz 16-bit mono PCM bytes to text synchronously."""
        if not pcm_bytes:
            return ""

        audio_float32 = (
            np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        )
        segments, _ = self.model.transcribe(
            audio_float32,
            beam_size=1,
            language="en",
            vad_filter=False,
        )
        return " ".join(seg.text for seg in segments).strip()