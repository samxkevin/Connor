"""Case-insensitive audit of tracked repository text for notebook-host-specific references."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
# Construct the restricted host token without embedding its spelling in this source file.
RESTRICTED = bytes((99, 111, 108, 97, 98)).decode("ascii").casefold()


def tracked_paths() -> list[Path]:
    result = subprocess.run(
        ["git", "ls-files", "-z"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    return [ROOT / item.decode("utf-8") for item in result.stdout.split(b"\0") if item]


def main() -> int:
    checked = 0
    matches: list[str] = []
    for path in tracked_paths():
        try:
            data = path.read_bytes()
            if b"\0" in data:
                continue
            content = data.decode("utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        checked += 1
        if RESTRICTED in content.casefold() or RESTRICTED in path.as_posix().casefold():
            matches.append(path.relative_to(ROOT).as_posix())
    if matches:
        print("Notebook portability audit FAILED. Restricted host references found:")
        for name in sorted(set(matches)):
            print(f" - {name}")
        return 1
    print(f"Notebook portability audit PASS: {checked} tracked text files scanned case-insensitively.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
