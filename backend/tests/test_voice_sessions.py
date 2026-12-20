import threading
import time

import pytest

from notebooks.voice_sessions import VoiceSessionStore, _sniff_mime


class Decoded:
    size = 16_000


def test_audio_mime_sniffer_handles_browser_defaults_and_supported_containers():
    assert _sniff_mime(b"RIFFxxxxWAVE" + b"0" * 128, "application/octet-stream") == "audio/wav"
    assert _sniff_mime(b"OggS" + b"0" * 128, "") == "audio/ogg"
    assert _sniff_mime(bytes.fromhex("1a45dfa3") + b"0" * 128, "") == "audio/webm"
    assert _sniff_mime(b"0000ftyp" + b"0" * 128, "") == "audio/mp4"
    with pytest.raises(ValueError, match="unsupported"):
        _sniff_mime(b"x" * 128, "audio/unknown")


def test_voice_session_validates_byte_count_serializes_turns_and_keeps_context_isolated():
    observed = []
    store = VoiceSessionStore(
        decoder=lambda raw: Decoded(),
        turn_handler=lambda raw, mime, turn, context: observed.append((raw, mime, turn, list(context))) or {
            "transcript": f"heard-{turn}", "answer": f"answer-{turn}", "citations": [], "tools": [],
        },
    )
    first = store.create()
    second = store.create()
    raw = b"OggS" + b"x" * 300
    one = store.process(first, "1", raw, "application/octet-stream")
    two = store.process(first, "2", raw, "audio/ogg;codecs=opus")
    isolated = store.process(second, "1", raw, "audio/ogg")
    assert one["received_audio_bytes"] == len(raw) and one["turn_id"] == "1"
    assert observed[1][3] == [{"role": "user", "content": "heard-1"}, {"role": "assistant", "content": "answer-1"}]
    assert observed[2][3] == []
    assert isolated["session_id"] == second and store.session_count() == 2
    with pytest.raises(ValueError, match="already processed"):
        store.process(first, "2", raw, "audio/ogg")
    assert store.end(first) and store.session_count() == 1
    with pytest.raises(ValueError, match="expired"):
        store.process(first, "3", raw, "audio/ogg")
    store.close()
    assert store.session_count() == 0


def test_voice_session_rejects_empty_oversized_and_invalid_or_silent_audio():
    store = VoiceSessionStore(decoder=lambda raw: Decoded(), turn_handler=lambda *args: {})
    sid = store.create()
    with pytest.raises(ValueError, match="empty"):
        store.process(sid, "1", b"", "audio/webm")
    with pytest.raises(ValueError, match="too large"):
        store.process(sid, "2", b"x" * (3 * 1024 * 1024 + 1), "audio/webm")
    bad = VoiceSessionStore(decoder=lambda _raw: (_ for _ in ()).throw(ValueError("silent or invalid")), turn_handler=lambda *args: {})
    with pytest.raises(ValueError, match="silent or invalid"):
        bad.process(bad.create(), "1", b"x" * 200, "audio/webm")


def test_voice_turns_are_serialized_across_sessions():
    active = 0
    max_active = 0
    guard = threading.Lock()
    def handler(*args):
        nonlocal active, max_active
        with guard:
            active += 1
            max_active = max(max_active, active)
        time.sleep(.03)
        with guard:
            active -= 1
        return {"transcript": "hello", "answer": "hi"}
    store = VoiceSessionStore(decoder=lambda raw: Decoded(), turn_handler=handler)
    session_a, session_b = store.create(), store.create()
    raw = b"RIFFxxxxWAVE" + b"x" * 200
    threads = [threading.Thread(target=store.process, args=(sid, "1", raw, "audio/wav")) for sid in (session_a, session_b)]
    for thread in threads: thread.start()
    for thread in threads: thread.join()
    assert max_active == 1
