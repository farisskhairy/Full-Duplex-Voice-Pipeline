import asyncio
from fastapi import WebSocket, WebSocketDisconnect
from src.audio.vad import SileroVAD


class VoiceSession:
    CHUNK_BYTES = 1024  # 32ms at 16kHz, 16-bit mono PCM

    def __init__(self, websocket: WebSocket):
        self.ws = websocket
        self.vad = SileroVAD()

        self._incoming_buffer = bytearray()
        self.outbound_queue: asyncio.Queue[bytes] = asyncio.Queue()
        self.agent_speaking = False
        self.agent_task: asyncio.Task | None = None

    async def start(self):
        await self.ws.accept()
        try:
            async with asyncio.TaskGroup() as tg:
                tg.create_task(self._receiver_loop())
                tg.create_task(self._sender_loop())
                tg.create_task(self._demo_agent_trigger())
        except ExceptionGroup as eg:
            for exc in eg.exceptions:
                if isinstance(exc, WebSocketDisconnect):
                    print("Client disconnected.")
                else:
                    print(f"Session error: {exc}")
        finally:
            self._cleanup()

    async def _receiver_loop(self):
        while True:
            data = await self.ws.receive_bytes()
            self._incoming_buffer.extend(data)

            while len(self._incoming_buffer) >= self.CHUNK_BYTES:
                chunk = bytes(self._incoming_buffer[: self.CHUNK_BYTES])
                del self._incoming_buffer[: self.CHUNK_BYTES]

                if self.vad.is_speech(chunk):
                    if self.agent_speaking:
                        print("Barge-in detected; halting agent playback.")
                        self._execute_barge_in()

    async def _sender_loop(self):
        while True:
            chunk = await self.outbound_queue.get()
            await self.ws.send_bytes(chunk)
            self.outbound_queue.task_done()

    def _execute_barge_in(self):
        if self.agent_task is not None and not self.agent_task.done():
            self.agent_task.cancel()

        while not self.outbound_queue.empty():
            try:
                self.outbound_queue.get_nowait()
                self.outbound_queue.task_done()
            except asyncio.QueueEmpty:
                break

        self.agent_speaking = False

    async def _demo_agent_trigger(self):
        await asyncio.sleep(2)
        self.agent_task = asyncio.create_task(self._simulate_tts_generation())

    async def _simulate_tts_generation(self):
        """Simulates outbound speech for 3.2s (100 x 32ms frames) for barge-in testing."""
        self.agent_speaking = True
        print("Agent begins speaking...")
        try:
            for _ in range(100):
                await self.outbound_queue.put(b"\x00" * self.CHUNK_BYTES)
                await asyncio.sleep(0.032)
            self.agent_speaking = False
            print("Agent finished speaking.")
        except asyncio.CancelledError:
            self.agent_speaking = False
            print("Agent speech task cancelled by user.")
            raise

    def _cleanup(self):
        self._incoming_buffer.clear()
        self.agent_speaking = False
        while not self.outbound_queue.empty():
            try:
                self.outbound_queue.get_nowait()
                self.outbound_queue.task_done()
            except asyncio.QueueEmpty:
                break