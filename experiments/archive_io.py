"""Read original candidate archives without rewriting their contents.

The 3B GSM8K archive contains an embedded control character and line break in a
JSON string. The full JSON stream still contains all 1,319 question objects.
JSONDecoder(strict=False) recovers those string contents without changing them.
All other well-formed records are read through the same streaming interface.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any


def iter_records(path: Path) -> Iterator[dict[str, Any]]:
    decoder = json.JSONDecoder(strict=False)
    with path.open(encoding="utf-8") as handle:
        buffer = ""
        finished = False
        record_number = 0
        while True:
            if not finished:
                chunk = handle.read(4 * 1024 * 1024)
                if chunk:
                    buffer += chunk
                else:
                    finished = True
            offset = 0
            while True:
                while offset < len(buffer) and buffer[offset].isspace():
                    offset += 1
                if offset == len(buffer):
                    buffer = ""
                    break
                try:
                    record, end = decoder.raw_decode(buffer, offset)
                except json.JSONDecodeError as exc:
                    if finished:
                        raise ValueError(
                            f"Cannot read object {record_number + 1} in {path}: {exc}"
                        ) from exc
                    buffer = buffer[offset:]
                    break
                if not isinstance(record, dict):
                    raise ValueError(f"Object {record_number + 1} is not a dictionary")
                record_number += 1
                yield record
                offset = end
            if finished:
                return
