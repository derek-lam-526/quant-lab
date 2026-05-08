from __future__ import annotations

import json
from pathlib import Path

from quantlab.factor_lab.run_manager import list_factor_runs, resolve_factor_run
from quantlab.run_ids import short_run_id


def test_list_factor_runs_exposes_report_metadata(tmp_path: Path) -> None:
    run_path = tmp_path / "factor" / "2026-01-06_factor_research"
    run_path.mkdir(parents=True)
    (run_path / "metadata.json").write_text(
        json.dumps({
            "universe": "sector_etfs",
            "created_at": "2026-01-06T10:00:00",
            "factors": ["momentum", "low_vol"],
            "horizons": [21, 63],
        }),
        encoding="utf-8",
    )
    (run_path / "report.html").write_text("")

    runs = list_factor_runs(tmp_path)

    assert runs == [{
        "run_id": "2026-01-06_factor_research",
        "path": str(run_path),
        "universe": "sector_etfs",
        "created_at": "2026-01-06T10:00:00",
        "factors": "momentum,low_vol",
        "horizons": "21,63",
        "has_report": True,
        "short_id": short_run_id("factor", run_path.name),
    }]
    assert resolve_factor_run("factor_research", tmp_path) == run_path
