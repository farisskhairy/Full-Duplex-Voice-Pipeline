import numpy as np
import torch


class SileroVAD:
    def __init__(self, threshold: float = 0.5, sample_rate: int = 16000):
        self.threshold = threshold
        self.sample_rate = sample_rate
        self.model, _ = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            trust_repo=True,
        )
        self.model.eval()

    def is_speech(self, pcm_bytes: bytes) -> bool:
        """Return True if a 1024-byte (32ms) 16kHz 16-bit mono PCM frame contains speech."""
        audio_int16 = np.frombuffer(pcm_bytes, dtype=np.int16)
        audio_float32 = audio_int16.astype(np.float32) / 32768.0
        tensor = torch.from_numpy(audio_float32)

        with torch.no_grad():
            speech_prob = self.model(tensor, self.sample_rate).item()

        return speech_prob > self.threshold