import numpy as np
import sounddevice as sd
import torch
from collections import deque
from faster_whisper import WhisperModel
from silero_vad import VADIterator, load_silero_vad

class SpeechEngine:
    def __init__(self):
        self.MIN_RECORDING_DURATION = 0.5
        """Minimale Aufnahmelänge in Sekunden, sonst wird verworfen"""

        self.SAMPLE_RATE = 16000
        self.BLOCK_SIZE = 512

        print("Lade Silero VAD...")
        self.vad_model = load_silero_vad()
        self.vad = VADIterator(
            self.vad_model,
            sampling_rate=self.SAMPLE_RATE,
            threshold=0.5,
            min_silence_duration_ms=500,
            speech_pad_ms=150,
        )
        
        print("Lade WhisperModel (large-v3) auf die GPU...")
        self.whisper = WhisperModel("large-v3", device="cuda", compute_type="int8_float16")

        self.record_buffer = []
        """Buffer mit Recordings für aktuellen Satz"""
        self.pre_buffer = deque(maxlen=15)
        """Buffer mit pre-recording, damit nicht abgehackt ist"""
        self.recording = False
        """Ob wir aktuell am sammeln sind für einen Satz"""
        
        self._callback = None
        self._on_speech_start_callback = None
        
    def on_sentence(self, function):
        self._callback = function
        
    def on_speech_start(self, function):
        """Wird aufgerufen, sobald eine neue Aufnahme startet (z.B. für Barge-In/Interrupt)."""
        self._on_speech_start_callback = function
        
    def _on_sentence(self, audio_data):
        segments, info = self.whisper.transcribe(
            audio_data, 
            language="de",
            vad_filter=False,
        )
        
        valid_segments = []
        for segment in segments:
            # Jedes Segment hat direkt das Attribut no_speech_prob
            print(f"Segment: {segment.text} | no_speech_prob: {getattr(segment, 'no_speech_prob', 'N/A')}")
            if hasattr(segment, 'no_speech_prob') and segment.no_speech_prob > 0.4:
                continue
            valid_segments.append(segment.text)
        
        text = "".join(valid_segments).strip()
        
        # Zu kurzen Text oder reine Rausch-Artefakte verwerfen
        # if len(text) < 2:
        #     return
        
        if text and self._callback:
            self._callback(text)

    def _on_recording(self):
        record = np.concatenate(self.record_buffer)
        
        self.recording = False
        self.record_buffer.clear()
        self.pre_buffer.clear()
        
        duration = len(record) / self.SAMPLE_RATE
        if duration < self.MIN_RECORDING_DURATION:
            print(f"Aufnahme zu kurz ({duration:.2f}s), verworfen")
            return
    
        self._on_sentence(record)
    
    def _on_audio(self, data, frames, time_info, status):
        if status:
            print(status)

        if data.ndim > 1 and data.shape[1] > 1:
            audio = np.mean(data, axis=1, dtype=np.float32)
        else:
            audio = data[:, 0] if data.ndim > 1 else data

        audio = np.asarray(audio, dtype=np.float32)
        if len(audio) != self.BLOCK_SIZE:
            print(
                f"Silero VAD erwartet {self.BLOCK_SIZE} Samples pro Block, "
                f"erhalten: {len(audio)}"
            )
            return

        with torch.inference_mode():
            speech_event = self.vad(torch.from_numpy(audio.copy()))

        if not self.recording:
            self.pre_buffer.append(audio.copy())
            if speech_event and "start" in speech_event:
                print("start recording")
                if self._on_speech_start_callback:
                    self._on_speech_start_callback()
                self.recording = True
                self.record_buffer = list(self.pre_buffer)
                self.pre_buffer.clear()
        else:
            self.record_buffer.append(audio.copy())
            if speech_event and "end" in speech_event:
                print("speech ended")
                self._on_recording()
    
    def __call__(self):
        print("Listening")
        with sd.InputStream(
            samplerate=self.SAMPLE_RATE,
            channels=1,
            blocksize=self.BLOCK_SIZE,
            dtype="float32",
            callback=self._on_audio,
        ):
            while True:
                sd.sleep(1000)