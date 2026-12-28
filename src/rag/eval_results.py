"""A results file that survives interruption: one JSON object per line, one line per item.

The evaluation runs against a rate-limited, quota-limited API and can be stopped at any point
(daily quota, Ctrl+C, a closed laptop). Each result is written the moment it is known, so the
next run reads the file, skips what is done and carries on. Nothing is rewritten in place.
"""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class ResultsFileError(ValueError):
    """The results file cannot be used (for example it belongs to another configuration)."""


class ResultsFile:
    """Append-only JSON-lines store keyed by one field (default `item_id`).

    The first line is a header `{"_header": {...}}` that names the run (configuration, model...).
    Opening an existing file with a different header is an error: mixing results from two
    configurations in one file would make the report wrong without any visible sign.
    """

    def __init__(self, path: Path, header: dict[str, Any], key: str = "item_id") -> None:
        self.path = Path(path)
        self.header = dict(header)
        self.key = key
        self._records: dict[str, dict[str, Any]] = {}
        self.damaged_lines = 0
        self._load()

    # ---- reading ---------------------------------------------------------------------------

    def _load(self) -> None:
        if not self.path.is_file() or self.path.stat().st_size == 0:
            self._write_header()
            return
        text = self.path.read_text(encoding="utf-8")
        lines = text.split("\n")
        found_header: dict[str, Any] | None = None
        for number, line in enumerate(lines, start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                # a run killed while writing leaves a cut-off last line; it is dropped, and the
                # item is simply done again
                self.damaged_lines += 1
                logger.warning("%s: line %d is damaged and is ignored", self.path.name, number)
                continue
            if not isinstance(obj, dict):
                self.damaged_lines += 1
                continue
            if "_header" in obj:
                if found_header is None:
                    found_header = obj["_header"]
                continue
            value = obj.get(self.key)
            if isinstance(value, str) and value:
                self._records[value] = obj  # a later line for the same item replaces the earlier
            else:
                self.damaged_lines += 1
        if found_header != self.header:
            raise ResultsFileError(
                f"{self.path.name} was written for a different run "
                f"({found_header!r}, now {self.header!r}). Use another file or delete this one."
            )
        if not text.endswith("\n"):
            # make sure the next appended record starts on its own line
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write("\n")

    def _write_header(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as handle:
            handle.write(json.dumps({"_header": self.header}, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())

    # ---- access ----------------------------------------------------------------------------

    def done(self) -> set[str]:
        return set(self._records)

    def get(self, item_id: str) -> dict[str, Any] | None:
        return self._records.get(item_id)

    def records(self) -> list[dict[str, Any]]:
        return list(self._records.values())

    def __len__(self) -> int:
        return len(self._records)

    # ---- writing ---------------------------------------------------------------------------

    def add(self, record: dict[str, Any]) -> None:
        """Append one result and make sure it reached the disk before returning."""
        value = record.get(self.key)
        if not isinstance(value, str) or not value:
            raise ValueError(f"a record needs a non-empty string '{self.key}'")
        if "_header" in record:
            raise ValueError("'_header' is reserved")
        line = json.dumps(record, ensure_ascii=False, sort_keys=True)
        if "\n" in line:  # json.dumps escapes newlines; this guards the one-line-per-record rule
            raise ValueError("record cannot be written on one line")
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        self._records[value] = record
