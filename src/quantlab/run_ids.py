"""Short run identifiers and shared run resolution helpers."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable
from pathlib import Path

LAB_PREFIXES = {
    "portfolio": "p",
    "factor": "f",
    "trading": "t",
    "alpha": "a",
}

_BASE36_ALPHABET = "0123456789abcdefghijklmnopqrstuvwxyz"
SHORT_HASH_LENGTH = 5


def _base36(number: int, *, width: int) -> str:
    if number < 0:
        raise ValueError("number must be non-negative")
    chars: list[str] = []
    while number:
        number, remainder = divmod(number, 36)
        chars.append(_BASE36_ALPHABET[remainder])
    encoded = "".join(reversed(chars or ["0"]))
    return encoded.rjust(width, "0")[-width:]


def short_run_id(lab: str, run_id: str, *, length: int = SHORT_HASH_LENGTH) -> str:
    """Return a stable compact handle like ``p-k9x2m`` for a run directory name."""

    try:
        prefix = LAB_PREFIXES[lab]
    except KeyError as exc:
        raise ValueError(f"Unknown lab: {lab}") from exc
    digest = hashlib.sha1(f"{lab}:{run_id}".encode()).digest()
    bucket = int.from_bytes(digest, "big") % (36**length)
    return f"{prefix}-{_base36(bucket, width=length)}"


def with_short_id(run: dict, lab: str) -> dict:
    """Return a copy of a run row with a computed ``short_id`` field."""

    run_id = str(run.get("run_id", ""))
    return {**run, "short_id": short_run_id(lab, run_id) if run_id else ""}


def iter_run_dirs(search_dirs: Iterable[Path], is_run_dir: Callable[[Path], bool]) -> list[Path]:
    """Return unique valid run directories from the given scan roots."""

    seen: set[Path] = set()
    runs: list[Path] = []
    for scan_dir in search_dirs:
        if not scan_dir.exists():
            continue
        for path in sorted(scan_dir.iterdir(), reverse=True):
            if not path.is_dir():
                continue
            resolved = path.resolve()
            if resolved in seen or not is_run_dir(path):
                continue
            seen.add(resolved)
            runs.append(path)
    return runs


def resolve_run_reference(
    reference: str,
    *,
    lab: str,
    search_dirs: Iterable[Path],
    is_run_dir: Callable[[Path], bool],
    label: str,
) -> Path:
    """Resolve a run by path, full id, short id, or existing partial substring."""

    direct = Path(reference)
    if direct.exists() and direct.is_dir() and is_run_dir(direct):
        return direct

    runs = iter_run_dirs(search_dirs, is_run_dir)

    exact = [path for path in runs if path.name == reference]
    if exact:
        return _single_match(reference, exact, label)

    short_matches = [path for path in runs if short_run_id(lab, path.name) == reference]
    if short_matches:
        return _single_match(reference, short_matches, label)

    partial = [path for path in runs if reference in path.name]
    if partial:
        return _single_match(reference, partial, label)

    raise FileNotFoundError(f"{label} not found: {reference}")


def _single_match(reference: str, matches: list[Path], label: str) -> Path:
    unique: dict[Path, Path] = {path.resolve(): path for path in matches}
    if len(unique) == 1:
        return next(iter(unique.values()))
    names = [path.name for path in unique.values()]
    raise FileNotFoundError(f"Multiple {label.lower()}s match '{reference}': {names}")
