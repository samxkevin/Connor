"""Load and benchmark one real local model process, then exit to release its memory."""
from __future__ import annotations

import json

from app.providers.local_llm import LocalLLMProvider, detect_hardware


def main() -> None:
    hardware = detect_hardware()
    provider = LocalLLMProvider(hardware=hardware)
    metrics = provider.benchmark()
    print(json.dumps({
        "hardware": hardware.__dict__,
        "selected_model": provider.profile.__dict__,
        "measurements": metrics,
    }, indent=2))


if __name__ == "__main__":
    main()
