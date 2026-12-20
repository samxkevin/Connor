"""Offline speech-to-text and text-to-speech adapters; model weights run locally."""
from __future__ import annotations

from functools import lru_cache
from io import BytesIO
import importlib
import numpy as np

from app.config import settings


class _AudioValidationError(ValueError):
    """Expected user-facing audio validation failure, distinct from decoder ValueErrors."""


def _cuda_available() -> bool:
    try:
        return bool(importlib.import_module("torch").cuda.is_available())
    except Exception:
        return False


@lru_cache(maxsize=1)
def _stt_model():
    from faster_whisper import WhisperModel

    if _cuda_available():
        try:
            return WhisperModel(settings.whisper_model, device="cuda", compute_type="float16")
        except Exception as gpu_error:
            try:
                return WhisperModel(settings.whisper_model, device="cpu", compute_type="int8")
            except Exception as cpu_error:
                raise RuntimeError(
                    "Local speech recognition failed on both CUDA and CPU. "
                    f"CUDA error: {type(gpu_error).__name__}; CPU error: {type(cpu_error).__name__}."
                ) from cpu_error
    try:
        return WhisperModel(settings.whisper_model, device="cpu", compute_type="int8")
    except Exception as exc:
        raise RuntimeError(
            "Local speech recognition could not load on CPU. Check faster-whisper, audio codecs, "
            "system memory, and model download access."
        ) from exc


@lru_cache(maxsize=1)
def _tts_pipeline():
    from kokoro import KPipeline

    if _cuda_available():
        try:
            return KPipeline(lang_code="a", repo_id=settings.tts_model, device="cuda")
        except Exception as gpu_error:
            try:
                return KPipeline(lang_code="a", repo_id=settings.tts_model, device="cpu")
            except Exception as cpu_error:
                raise RuntimeError(
                    "Local speech synthesis failed on both CUDA and CPU. "
                    f"CUDA error: {type(gpu_error).__name__}; CPU error: {type(cpu_error).__name__}."
                ) from cpu_error
    try:
        return KPipeline(lang_code="a", repo_id=settings.tts_model, device="cpu")
    except Exception as exc:
        raise RuntimeError(
            "Local speech synthesis could not load on CPU. Check Kokoro, PyTorch, the selected voice, "
            "system memory, and model download access."
        ) from exc


def decode_audio(audio: bytes) -> np.ndarray:
    """Decode uploaded audio to validated mono float32 at 16 kHz using local codecs."""
    if not isinstance(audio, bytes) or not audio:
        raise ValueError("Audio upload is empty")
    try:
        av = importlib.import_module("av")
        resampler = av.AudioResampler(format="fltp", layout="mono", rate=16000)
        chunks: list[np.ndarray] = []
        with av.open(BytesIO(audio)) as container:
            if not container.streams.audio:
                raise _AudioValidationError("No audio stream was found")
            for frame in container.decode(audio=0):
                for converted in resampler.resample(frame):
                    chunks.append(converted.to_ndarray().reshape(-1).astype(np.float32))
            for converted in resampler.resample(None):
                chunks.append(converted.to_ndarray().reshape(-1).astype(np.float32))
        if not chunks:
            raise _AudioValidationError("Audio contains no decodable samples")
        samples = np.concatenate(chunks)
        if not np.isfinite(samples).all():
            raise _AudioValidationError("Audio contains non-finite samples")
        duration = len(samples) / 16000
        if duration < 0.25:
            raise _AudioValidationError("Audio is too short to transcribe")
        if duration > settings.voice_max_seconds:
            raise _AudioValidationError(f"Audio exceeds the {settings.voice_max_seconds}-second duration limit")
        if float(np.max(np.abs(samples))) < 1e-5:
            raise _AudioValidationError("Audio is silent")
        return samples
    except _AudioValidationError:
        raise
    except Exception as exc:
        raise ValueError("Audio could not be decoded. Upload a valid WAV, MP3, WebM or MP4 recording.") from exc


def transcribe_audio(audio: bytes) -> str:
    samples = decode_audio(audio)
    try:
        segments, _info = _stt_model().transcribe(samples, beam_size=5, vad_filter=True, language="en")
        transcript = " ".join(segment.text.strip() for segment in segments).strip()
    except Exception as exc:
        raise RuntimeError("Local speech recognition failed during inference") from exc
    if not transcript or len(transcript) > 2000:
        raise ValueError("Speech recognition returned an empty or oversized transcript")
    return transcript


def synthesize_wav(text: str) -> bytes:
    """Synthesize only already-redacted response text and return in-memory WAV bytes."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Speech text is empty")
    safe_text = text.strip()[:1500]
    try:
        import soundfile as sf
        pipeline = _tts_pipeline()
        pieces = []
        for _graphemes, _phonemes, audio in pipeline(safe_text, voice=settings.tts_voice, speed=1.0):
            if audio is not None:
                if hasattr(audio, "detach"):
                    audio = audio.detach().cpu().numpy()
                piece = np.asarray(audio, dtype=np.float32).reshape(-1)
                if piece.size:
                    pieces.append(piece)
        if not pieces:
            raise RuntimeError("Synthesis returned no audio frames")
        samples = np.concatenate(pieces)
        output = BytesIO()
        sf.write(output, samples, 24000, format="WAV", subtype="PCM_16")
        return output.getvalue()
    except Exception as exc:
        raise RuntimeError("Local speech synthesis failed; no remote service fallback is configured") from exc
