import queue
import re
import threading
from typing import Callable

import numpy as np
from time import time
import sounddevice as sd
from faster_qwen3_tts import FasterQwen3TTS

from abc import abstractmethod, ABC


SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
SOFT_BREAK = re.compile(r"[,;:!?]\s+|\s+-\s+")
TTS_GROUP_SENTENCES = 2
TTS_GROUP_MAX_CHARS = 240
TTS_SENTENCE_PAUSE = {
    ".": 0.24,
    "!": 0.30,
    "?": 0.32,
}


class Flanger:
    def __init__(self, samplerate, rate_hz=0.25, depth_ms=2.0, base_delay_ms=3.0, mix=0.5):
        self.sr = samplerate
        self.rate_hz = rate_hz          # LFO-Geschwindigkeit (Hz) – wie "schnell" der Sweep ist
        self.depth = depth_ms / 1000 * samplerate     # Schwankungsbreite des Delays
        self.base_delay = base_delay_ms / 1000 * samplerate  # Basis-Delay
        self.mix = mix                  # 0 = trocken, 1 = nur Effekt
        self.sample_idx = 0             # globaler Sample-Zähler für kontinuierliche LFO-Phase
        max_delay = int(self.base_delay + self.depth) + 2
        self.history = np.zeros(max_delay, dtype=np.float32)  # letzte Samples für nahtlose Chunks

    def __call__(self, chunk):
        n = len(chunk)
        t = (self.sample_idx + np.arange(n)) / self.sr
        lfo = (np.sin(2 * np.pi * self.rate_hz * t) + 1) / 2       # 0..1
        delay = self.base_delay + lfo * self.depth                 # Delay in Samples

        combined = np.concatenate([self.history, chunk])
        hist_len = len(self.history)

        target_pos = hist_len + np.arange(n) - delay
        idx0 = np.floor(target_pos).astype(int)
        frac = target_pos - idx0
        idx0 = np.clip(idx0, 0, len(combined) - 2)
        delayed = combined[idx0] * (1 - frac) + combined[idx0 + 1] * frac

        out = chunk * (1 - self.mix) + delayed * self.mix

        self.history = combined[-hist_len:]
        self.sample_idx += n
        return out.astype(np.float32)


class SmoothStreamPlayer:
    def __init__(self, samplerate, prebuffer_seconds=1.2, on_playback_update=None):
        self.samplerate = samplerate
        self.on_playback_update = on_playback_update
        self._playing = False
        self._last_playback_update = 0.0
        self.q = queue.Queue()
        self.buffer = np.array([], dtype=np.float32)
        
        self._prebuffer_samples = int(samplerate * prebuffer_seconds)
        self._buffered_samples = 0
        self._started = False
        
        self.stream = sd.OutputStream(
            samplerate=samplerate, 
            channels=1, 
            dtype='float32',
            blocksize=1024,
            callback=self._audio_callback
        )

    def _report_playback(self, playing, samples):
        now = time()
        if self._playing == playing and now - self._last_playback_update < 0.1:
            return
        self._playing = playing
        self._last_playback_update = now
        if self.on_playback_update:
            level = float(np.sqrt(np.mean(samples * samples))) if playing else 0.0
            self.on_playback_update(playing, level)

    def _audio_callback(self, outdata, frames, time, status):
        while len(self.buffer) < frames:
            try:
                next_chunk = self.q.get_nowait()
                self.buffer = np.concatenate((self.buffer, next_chunk))
            except queue.Empty:
                break

        if len(self.buffer) >= frames:
            outdata[:, 0] = self.buffer[:frames]
            self.buffer = self.buffer[frames:]
        else:
            outdata[:len(self.buffer), 0] = self.buffer    
            outdata[len(self.buffer):, 0] = 0
            self.buffer = np.array([], dtype=np.float32)
        self._report_playback(bool(np.any(outdata)), outdata[:, 0])

    def add(self, chunk):
        self.q.put(chunk)
        if not self._started:
            self._buffered_samples += len(chunk)
            if self._buffered_samples >= self._prebuffer_samples:
                self.stream.start()
                self._started = True

    def clear(self):
        """Sofortiger Stop: Queue und Buffer leeren, Stream bleibt offen."""
        while not self.q.empty():
            try:
                self.q.get_nowait()
                self.q.task_done()
            except queue.Empty:
                break
        self.buffer = np.array([], dtype=np.float32)

    def close(self):
        if not self._started:
            self.stream.start()
            self._started = True
        
        while not self.q.empty() or len(self.buffer) > 0:
            threading.Event().wait(0.05)
        
        self.stream.stop()
        self.stream.close()
        self._report_playback(False, np.array([], dtype=np.float32))

    def close_immediately(self):
        self.clear()
        if self._started:
            self.stream.stop()
        self.stream.close()
        self._report_playback(False, np.array([], dtype=np.float32))
        
    def abort(self):
        self.clear()
        if self._started:
            self.stream.abort()
        self.stream.close()
        self._report_playback(False, np.array([], dtype=np.float32))

class TTS(ABC):
    def __init__(self, model: str, language: str = "German"):
        print("Lade FasterQwen3TTS auf die Grafikkarte...")
        print("from pretrained")
        self.model = FasterQwen3TTS.from_pretrained(model)
        print("pretrained loaded")
        self.language = language
        
        self.prepared = False
        self._interrupt_event = threading.Event()
        self._player_lock = threading.Lock()
        self.on_playback_update: Callable[[bool, float], None] | None = None
        self.player = None
        self.flanger = None
        self.text_buffer = ""
        self._sentence_buffer = []
        self._sentence_chars = 0
        self._text_queue = None
        self._worker = None
        
        print("warming up")
        self.warmup()
        print("warmed up")

    def warmup(self):
        # print("Führe CUDA-Graph Warmup aus...")
        for _, _, _ in self.generate_streaming(
            text="Warmup."
        ):
            break

    @abstractmethod
    def generate_streaming(self, text: str):
        pass
    
    def _synthesize(self, text: str, close_player=True):
        try:
            for audio_chunk, sr, timing in self.generate_streaming(text):
                if self._interrupt_event.is_set():
                    print("Synthese unterbrochen")
                    break

                with self._player_lock:
                    if self._interrupt_event.is_set():
                        break
                    if self.player is None:
                        self.player = SmoothStreamPlayer(
                            samplerate=sr,
                            on_playback_update=self.on_playback_update,
                        )
                        self.flanger = Flanger(sr)
                    audio_chunk = self.flanger(audio_chunk)
                    self.player.add(audio_chunk)
        finally:
            with self._player_lock:
                if self.player:
                    if close_player or self._interrupt_event.is_set():
                        if self._interrupt_event.is_set():
                            self.player.abort()
                        else:
                            self.player.close()
                        self.player = None
                        self.flanger = None

    def _stream_worker(self):
        text_queue = self._text_queue
        try:
            while True:
                text = text_queue.get()
                try:
                    if text is None:
                        return
                    if not self._interrupt_event.is_set():
                        group_text, pause = text
                        self._synthesize(group_text, close_player=False)
                        if pause:
                            self._add_pause(pause)
                finally:
                    text_queue.task_done()
        finally:
            with self._player_lock:
                if self.player:
                    if self._interrupt_event.is_set():
                        self.player.abort()
                    else:
                        self.player.close()
                    self.player = None
                    self.flanger = None

    def _add_pause(self, seconds):
        with self._player_lock:
            if self.player is not None and not self._interrupt_event.is_set():
                self.player.add(np.zeros(int(self.player.samplerate * seconds), dtype=np.float32))

    def _queue_sentence_group(self, final=False):
        if not self._sentence_buffer or self._text_queue is None:
            return

        text = " ".join(self._sentence_buffer).strip()
        last_char = text[-1:] if text else ""
        pause = 0.0 if final else self._sentence_pause(last_char)
        self._text_queue.put((text, pause))
        self._sentence_buffer.clear()
        self._sentence_chars = 0

    @staticmethod
    def _sentence_pause(last_char):
        return TTS_SENTENCE_PAUSE.get(last_char, 0.18)
        
    
    def synthesize(self, text: str):
        """Volles Synthesizing und Playback in einem Schritt."""
        self.prepare(start_worker=False)
        self._synthesize(text)
        self.finish_up()


    def interrupt(self):
        """Stoppt laufende Synthese und Wiedergabe sofort."""
        print("Interrupt empfangen! Stoppe TTS...")
        self._interrupt_event.set()
        with self._player_lock:
            print("in lock")
            if self.player:
                self.player.abort()
                self.player = None
        self.text_buffer = ""

    def prepare(self, start_worker=True):
        self.text_buffer = ""
        self._sentence_buffer.clear()
        self._sentence_chars = 0
        with self._player_lock:
            if self.player:
                self.player.close_immediately()
                self.player = None
            self.flanger = None
        self._interrupt_event.clear()
        self._text_queue = queue.Queue() if start_worker else None
        self._worker = None
        if start_worker:
            self._worker = threading.Thread(target=self._stream_worker, daemon=True)
            self._worker.start()
            
        self.prepared = True

        
    def process_chunk(self, chunk):
        if self._interrupt_event.is_set():
            return

        token = chunk['message'].get('content')
        if token:
            self.text_buffer += token
        return
        
        if not token:
            return

        self.text_buffer += token
        parts = SENTENCE_END.split(self.text_buffer)
        self.text_buffer = parts.pop()

        for sentence in parts:
            sentence = sentence.strip()
            if not sentence:
                continue
            self._sentence_buffer.append(sentence)
            self._sentence_chars += len(sentence)
            if (
                len(self._sentence_buffer) >= TTS_GROUP_SENTENCES
                or self._sentence_chars >= TTS_GROUP_MAX_CHARS
            ):
                self._queue_sentence_group()

        # Bei einem sehr langen, noch nicht abgeschlossenen Satz nicht bis zum
        # naechsten Punkt warten. Die Trennung bleibt an einer Sprechpause.
        if len(self.text_buffer) >= TTS_GROUP_MAX_CHARS:
            soft_breaks = list(SOFT_BREAK.finditer(self.text_buffer, 120))
            if soft_breaks:
                split_at = soft_breaks[-1].end()
                self._sentence_buffer.append(self.text_buffer[:split_at].strip())
                self._sentence_chars += split_at
                self.text_buffer = self.text_buffer[split_at:].lstrip()
                self._queue_sentence_group()
        
    def finish_up(self):
        if self._interrupt_event.is_set():
            with self._player_lock:
                if self.player:
                    self.player.close_immediately()
                    self.player = None
            return

        if self.text_buffer.strip():
            self._sentence_buffer.append(self.text_buffer.strip())
            self._sentence_chars += len(self.text_buffer.strip())
        self._queue_sentence_group(final=True)
        if self._text_queue is not None and self._worker is not None:
            self._text_queue.put(None)
            
        self.prepared = False

class VocieDesign(TTS):
    def __init__(
        self, 
        model="Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign", 
        instruct="A cold, dry, arrogant, and condescending female voice with a subtly mocking undertone. She speaks with a low-alto pitch, flat intonation, and a strong German accent, teasing the listener from a position of detached superiority."
    ):
        self.instruct = instruct
        super().__init__(model=model)
        
    def generate_streaming(self, text):
        return self.model.generate_voice_design_streaming(
            text=text,
            instruct=self.instruct,
            language=self.language,
            chunk_size=12,
        )
        

class VoiceCloning(TTS):
    ref_audio_path = ""
    ref_text = ""
    
    def __init__(self, model="Qwen/Qwen3-TTS-12Hz-1.7B-Base"):
        super().__init__(model=model)
    
    def generate_streaming(self, text):
        return self.model.generate_voice_clone_streaming(
            text=text,
            ref_audio=self.ref_audio_path,
            ref_text=self.ref_text,
            language=self.language,
            chunk_size=12,
            temperature=0.7
        )
    
class NFS(VoiceCloning):
    ref_audio_path = "C:\\Users\\usr\\Desktop\\Projects\\python\\capri\\capri\\tts\\nfs\\refaudio.wav"
    ref_text="Willkommen in der Stadt Fairhaven. Heimat der intensivsten Straßenrennen des Planeten. Sie sind die Most Wanted. Besiege sie und werde Nummer 1."