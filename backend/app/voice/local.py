"""Offline speech-to-text and text-to-speech adapters; model weights run locally."""
from __future__ import annotations

from functools import lru_cache
from io import BytesIO
import contextvars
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
    """Local Kokoro speech synthesis with an honest two-backend chain.

    1. The classic ``kokoro`` KPipeline when its runtime and weights are
       available (e.g. a notebook runtime that can fetch them).
    2. A fully offline ONNX backend (pip-shipped Kokoro-82M int8 weights and
       the 54-voice pack, no network at all) that exposes the same
       ``(graphemes, phonemes, audio)`` iteration the synthesizer consumes.

    Raises RuntimeError when neither local backend loads; no remote fallback
    is ever configured.
    """
    first_error: Exception | None = None
    try:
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
        return KPipeline(lang_code="a", repo_id=settings.tts_model, device="cpu")
    except Exception as exc:  # noqa: BLE001
        first_error = exc
    try:
        import vrp_kokoro_model
        import vrp_kokoro_voices
        from kokoro_onnx import Kokoro

        kokoro = Kokoro(vrp_kokoro_model.MODEL, vrp_kokoro_voices.VOICES)

        class _OfflineKokoroPipeline:
            """KPipeline-compatible iterator over the offline ONNX backend."""

            def __call__(self, text: str, voice: str = "am_michael", speed: float = 1.0):
                audio, _sample_rate = kokoro.create(text, voice=voice, speed=float(speed))
                yield None, None, audio

        return _OfflineKokoroPipeline()
    except Exception as exc:
        raise RuntimeError(
            "Local speech synthesis could not load on CPU. Check Kokoro, the selected voice, "
            f"system memory, and local model availability (classic runtime: "
            f"{type(first_error).__name__ if first_error is not None else 'unavailable'}; "
            f"offline ONNX runtime: {type(exc).__name__})."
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
    text, _confidence = transcribe_audio_with_confidence(audio)
    return text


# Domain vocabulary the base Whisper model frequently mishears. The phrases are
# passed as ASR hints (initial prompt + hotwords) so recognisable wording comes
# back unchanged instead of being rewritten into homophone junk such as
# "I never leave" for "annual leave". The hints bias decoding only; they are
# never appended to or substituted for the recognised transcript.
ASR_INITIAL_PROMPT = (
    "Common phrases in this HR and IT assistant: annual leave, leave balance, "
    "leave request, manager approval, IT assets, password reset, helpdesk ticket, "
    "employee portal, working days, carry over, working from home."
)
ASR_HOTWORDS = [
    "annual leave", "leave balance", "leave request", "manager approval",
    "IT assets", "password reset", "helpdesk ticket", "employee portal",
    "working days", "carry over", "sick leave", "work from home",
]

# ContextVar carrying the confidence of the most recent transcription in this
# request/task. Reset before every transcription so a monkeypatched or failed
# run can never leak a stale value into the confirmation decision.
_last_confidence: contextvars.ContextVar[float | None] = contextvars.ContextVar(
    "connor_transcribe_confidence", default=None
)


def reset_transcription_confidence() -> None:
    """Clear the confidence slot before a transcription runs."""
    _last_confidence.set(None)


def last_transcription_confidence() -> float | None:
    """Confidence (word-count-weighted average segment log-prob) of the last transcription, or None when unavailable."""
    return _last_confidence.get()


def transcribe_audio_with_confidence(audio: bytes) -> tuple[str, float | None]:
    """Run local ASR and also return a confidence estimate for confirmation gating.

    Confidence is the word-count-weighted average of segment ``avg_logprob``
    from faster-whisper (higher, i.e. less negative, is more confident). It is
    None when the model/segments do not provide log-probabilities, in which
    case the caller must not block the turn on an unknown value.
    """
    reset_transcription_confidence()
    samples = decode_audio(audio)
    try:
        segments, _info = _stt_model().transcribe(
            samples,
            beam_size=5,
            vad_filter=True,
            language="en",
            # Domain hints: bias decoding toward the assistant's vocabulary and
            # stop the model from copying its own previous (possibly mangled)
            # output into this utterance.
            condition_on_previous_text=False,
            initial_prompt=ASR_INITIAL_PROMPT,
            # faster-whisper accepts the hotword bias as one string, not a list.
            hotwords=", ".join(ASR_HOTWORDS),
        )
        parts: list[str] = []
        weighted_sum = 0.0
        weight_total = 0
        for segment in segments:
            text = segment.text.strip()
            if not text:
                continue
            parts.append(text)
            logprob = getattr(segment, "avg_logprob", None)
            if logprob is None:
                continue
            words = getattr(segment, "words", None)
            weight = len(words) if words else max(1, len(text.split()))
            weighted_sum += float(logprob) * weight
            weight_total += weight
        transcript = " ".join(parts).strip()
        confidence = (weighted_sum / weight_total) if weight_total else None
    except Exception as exc:
        raise RuntimeError("Local speech recognition failed during inference") from exc
    _last_confidence.set(confidence)
    if not transcript or len(transcript) > 2000:
        raise _AudioValidationError("Speech recognition returned an empty or unintelligible transcript")
    return transcript, confidence


def prepare_text_for_speech(text: str) -> str:
    """Normalize stylized branding so TTS pronounces 'Connor' naturally."""
    import re
    cleaned = re.sub(r"\bC\.O\.N\.N\.O\.R\.?", "Connor", text)
    cleaned = re.sub(r"\bCONNOR\b", "Connor", cleaned)
    return cleaned.strip()[:4000]


def synthesize_wav(text: str) -> bytes:
    """Synthesize only already-redacted response text and return in-memory WAV bytes."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Speech text is empty")
    safe_text = prepare_text_for_speech(text)
    if not safe_text:
        raise ValueError("Speech text is empty")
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
