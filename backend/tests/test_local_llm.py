from app.providers.local_llm import HardwareProfile, LocalLLMProvider, choose_model, detect_hardware


def test_selects_quantized_compact_model_for_sufficient_gpu():
    profile = HardwareProfile(True, "test gpu", 12.0, 32.0)
    chosen = choose_model(profile)
    assert chosen.model_id == "Qwen/Qwen2.5-1.5B-Instruct"
    assert chosen.load_in_4bit and chosen.device == "cuda"


def test_selects_smaller_quantized_model_for_limited_gpu():
    chosen = choose_model(HardwareProfile(True, "small gpu", 5.0, 16.0))
    assert chosen.model_id == "Qwen/Qwen2.5-0.5B-Instruct"
    assert chosen.load_in_4bit


def test_cpu_profile_uses_small_local_model_without_quantization():
    chosen = choose_model(HardwareProfile(False, None, 0.0, 16.0))
    assert chosen.model_id == "Qwen/Qwen2.5-0.5B-Instruct"
    assert chosen.device == "cpu" and not chosen.load_in_4bit


def test_explicit_model_selection_is_preserved():
    chosen = choose_model(HardwareProfile(False, None, 0.0, 8.0), "local/test-model")
    assert chosen.model_id == "local/test-model"


def test_detect_hardware_uses_free_vram_when_available():
    class FakeCuda:
        @staticmethod
        def is_available():
            return True
        @staticmethod
        def current_device():
            return 0
        @staticmethod
        def get_device_properties(_index):
            return type("Properties", (), {"name": "fake GPU", "total_memory": 12 * 1024**3})()
        @staticmethod
        def mem_get_info(_index):
            return 4 * 1024**3, 12 * 1024**3

    fake_torch = type("FakeTorch", (), {"cuda": FakeCuda})
    profile = detect_hardware(fake_torch)
    assert profile.cuda_available and profile.gpu_name == "fake GPU"
    assert profile.vram_gb == 4.0


def test_cpu_model_selection_uses_available_not_total_ram():
    import pytest

    with pytest.raises(MemoryError, match="available system RAM"):
        choose_model(HardwareProfile(False, None, 0.0, 4.0))
    with pytest.raises(MemoryError, match="available system RAM"):
        choose_model(HardwareProfile(False, None, 0.0, 0.0), "local/custom-model")


def test_detect_hardware_records_available_system_ram(monkeypatch):
    import importlib

    class FakeCuda:
        @staticmethod
        def is_available(): return False

    fake_torch = type("FakeTorch", (), {"cuda": FakeCuda})()
    fake_psutil = type("FakePsutil", (), {
        "virtual_memory": staticmethod(lambda: type("Memory", (), {"total": 64 * 1024**3, "available": 3 * 1024**3})())
    })()
    original = importlib.import_module
    def fake_import(name, *args, **kwargs):
        if name == "torch": return fake_torch
        if name == "psutil": return fake_psutil
        return original(name, *args, **kwargs)
    monkeypatch.setattr(importlib, "import_module", fake_import)
    assert detect_hardware().ram_gb == 3.0


def test_load_failure_is_explicit(monkeypatch):
    provider = LocalLLMProvider(hardware=HardwareProfile(False, None, 0.0, 8.0))
    import importlib
    original = importlib.import_module

    def fake(name, *args, **kwargs):
        if name == "torch":
            class FakeTorch:
                float32 = "float32"
            return FakeTorch()
        if name == "transformers":
            class FakeAuto:
                @staticmethod
                def from_pretrained(*args, **kwargs):
                    raise OSError("offline model registry")
            return type("FakeTransformers", (), {
                "AutoTokenizer": FakeAuto,
                "AutoModelForCausalLM": FakeAuto,
            })
        return original(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", fake)
    import pytest
    with pytest.raises(RuntimeError, match="Could not load local model"):
        provider.load()
