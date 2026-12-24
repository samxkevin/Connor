import io
import math
import struct
import wave
from types import SimpleNamespace

import numpy as np
import pytest

from app.voice import local


def test_audio_validation_rejects_empty_and_invalid_payloads():
    with pytest.raises(ValueError, match="empty"):
        local.decode_audio(b"")
    with pytest.raises(ValueError, match="could not be decoded"):
        local.decode_audio(b"not an audio container")


def test_decode_audio_resamples_valid_wave_to_16khz():
    pytest.importorskip("av")
    rate = 44100
    frames = [
        int(8000 * math.sin(2 * math.pi * 440 * index / rate))
        for index in range(rate)
    ]
    payload = struct.pack("<" + "h" * len(frames), *frames)
    output = io.BytesIO()
    with wave.open(output, "wb") as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(rate)
        stream.writeframes(payload)
    samples = local.decode_audio(output.getvalue())
    assert samples.dtype == np.float32
    assert 15990 <= samples.size <= 16010
    assert np.isfinite(samples).all()


def test_transcription_uses_the_local_model(monkeypatch):
    class FakeModel:
        def transcribe(self, samples, **kwargs):
            assert samples.size == 4000
            assert kwargs["language"] == "en"
            return [SimpleNamespace(text="How do I request leave?")], object()

    monkeypatch.setattr(local, "decode_audio", lambda _audio: np.ones(4000, dtype=np.float32))
    monkeypatch.setattr(local, "_stt_model", lambda: FakeModel())
    assert local.transcribe_audio(b"fake-audio") == "How do I request leave?"


def test_tts_returns_wav_bytes_from_local_pipeline(monkeypatch):
    class FakePipeline:
        def __call__(self, text, voice, speed):
            assert text == "A redacted synthetic answer."
            assert voice
            assert speed == 1.0
            yield None, None, np.array([0.1, -0.1], dtype=np.float32)

    class FakeSoundFile:
        @staticmethod
        def write(file, samples, rate, format, subtype):
            assert samples.size == 2 and rate == 24000
            assert format == "WAV" and subtype == "PCM_16"
            file.write(b"RIFF0000WAVE")

    monkeypatch.setattr(local, "_tts_pipeline", lambda: FakePipeline())
    monkeypatch.setitem(__import__("sys").modules, "soundfile", FakeSoundFile())
    audio = local.synthesize_wav("A redacted synthetic answer.")
    assert audio.startswith(b"RIFF") and b"WAVE" in audio


def test_tts_rejects_empty_text_before_loading_model():
    with pytest.raises(ValueError, match="empty"):
        local.synthesize_wav("   ")
