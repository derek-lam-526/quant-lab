from __future__ import annotations

import re
from pathlib import Path

import pytest

from quantlab.run_ids import resolve_run_reference, short_run_id


def _make_run(root: Path, name: str) -> Path:
    path = root / name
    path.mkdir(parents=True)
    return path


def test_short_run_id_is_stable_prefixed_and_five_base36_chars() -> None:
    run_id = "2026-05-08T13-29_core_etfs_risk_parity"

    first = short_run_id("portfolio", run_id)
    second = short_run_id("portfolio", run_id)

    assert first == second
    assert re.fullmatch(r"p-[0-9a-z]{5}", first)
    assert short_run_id("factor", run_id).startswith("f-")


def test_resolve_run_reference_supports_path_full_partial_and_short_id(tmp_path: Path) -> None:
    run = _make_run(tmp_path, "2026-05-08T13-29_core_etfs_risk_parity")

    def is_run_dir(path: Path) -> bool:
        return path.is_dir()

    assert (
        resolve_run_reference(
            str(run),
            lab="portfolio",
            search_dirs=[tmp_path],
            is_run_dir=is_run_dir,
            label="Portfolio run",
        )
        == run
    )
    assert (
        resolve_run_reference(
            run.name,
            lab="portfolio",
            search_dirs=[tmp_path],
            is_run_dir=is_run_dir,
            label="Portfolio run",
        )
        == run
    )
    assert (
        resolve_run_reference(
            "core_etfs",
            lab="portfolio",
            search_dirs=[tmp_path],
            is_run_dir=is_run_dir,
            label="Portfolio run",
        )
        == run
    )
    assert (
        resolve_run_reference(
            short_run_id("portfolio", run.name),
            lab="portfolio",
            search_dirs=[tmp_path],
            is_run_dir=is_run_dir,
            label="Portfolio run",
        )
        == run
    )


def test_resolve_run_reference_rejects_ambiguous_partial_matches(tmp_path: Path) -> None:
    _make_run(tmp_path, "2026-05-08T13-29_core_etfs_risk_parity")
    _make_run(tmp_path, "2026-05-08T13-30_core_etfs_equal_weight")

    with pytest.raises(FileNotFoundError, match="Multiple portfolio runs match"):
        resolve_run_reference(
            "core_etfs",
            lab="portfolio",
            search_dirs=[tmp_path],
            is_run_dir=lambda path: path.is_dir(),
            label="Portfolio run",
        )


def test_resolve_run_reference_rejects_short_id_collisions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _make_run(tmp_path, "run_one")
    _make_run(tmp_path, "run_two")

    monkeypatch.setattr("quantlab.run_ids.short_run_id", lambda lab, run_id: "p-00000")

    with pytest.raises(FileNotFoundError, match="Multiple portfolio runs match"):
        resolve_run_reference(
            "p-00000",
            lab="portfolio",
            search_dirs=[tmp_path],
            is_run_dir=lambda path: path.is_dir(),
            label="Portfolio run",
        )
