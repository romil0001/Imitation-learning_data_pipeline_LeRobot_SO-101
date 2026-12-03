"""Allowlisted bash script launcher + dashboard API."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dashboard import app as dash  # noqa: E402
from dashboard.script_launch import (  # noqa: E402
    SCRIPT_CATALOG,
    list_scripts,
    options_payload,
    start_script,
)


def test_catalog_files_exist() -> None:
    scripts_dir = ROOT / "scripts"
    assert SCRIPT_CATALOG
    for meta in SCRIPT_CATALOG:
        assert (scripts_dir / meta["file"]).is_file(), meta["file"]
        assert meta["id"]
        assert meta["category"] in {"operate", "eval", "train", "setup", "tools"}


def test_list_scripts_and_options() -> None:
    items = list_scripts(ROOT)
    assert any(s["id"] == "teleoperate" for s in items)
    assert all(s["exists"] for s in items)
    payload = options_payload(ROOT)
    assert "scripts" in payload
    assert payload["status"]["running"] is False
    assert "DATASET_NAME" in payload["allowed_env_keys"]


def test_start_unknown_script(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="unknown script"):
        start_script(tmp_path, script_id="not_a_real_script")


def test_start_rejects_bad_env(tmp_path: Path) -> None:
    (tmp_path / "scripts").mkdir()
    # Point catalog file into tmp via monkeypatch would be heavier; just hit sanitize via start
    # after creating a fake teleoperate script matching catalog name.
    fake = tmp_path / "scripts" / "06_teleoperate.sh"
    fake.write_text("#!/bin/bash\necho ok\n", encoding="utf-8")
    with pytest.raises(ValueError, match="env key not allowed"):
        start_script(tmp_path, script_id="teleoperate", env={"RM_RF": "1"})


def test_api_scripts_options(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(dash, "ROOT", ROOT)
    client = TestClient(dash.app)
    r = client.get("/api/scripts/options")
    assert r.status_code == 200
    data = r.json()
    assert any(s["id"] == "residual_rl" for s in data["scripts"])
    assert "running" in data["status"]


def test_api_control_page_is_dashboard() -> None:
    client = TestClient(dash.app)
    r = client.get("/control")
    assert r.status_code == 200
    # Same unified operator UI as /
    assert b"scripts-form" in r.content or b"script-select" in r.content
    assert b"Camera" in r.content or b"cams" in r.content


def test_api_scripts_start_unknown() -> None:
    client = TestClient(dash.app)
    r = client.post("/api/scripts/start", json={"script_id": "nope"})
    assert r.status_code == 400
