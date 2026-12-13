"""End-to-end CLI tests for `python -m biotrialquant reproduce --offline`."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import matplotlib.image as mpimg

from biotrialquant.schemas import ReproduceSummaryReport

REPO_ROOT = Path(__file__).resolve().parents[1]
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _find_single_artifact(root: Path, filename: str) -> Path:
    """Locate a generated output artifact under root by filename."""
    matches = sorted(root.rglob(filename))
    assert matches, f"Expected artifact {filename!r} under {root}, found none"
    return matches[0]


def test_cli_reproduce_offline_end_to_end(tmp_path: Path) -> None:
    """Run `python -m biotrialquant reproduce --offline` and verify all outputs."""
    env = {**os.environ, "NO_COLOR": "1", "TERM": "dumb"}
    help_proc = subprocess.run(
        [sys.executable, "-m", "biotrialquant", "reproduce", "--help"],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert help_proc.returncode == 0, (
        f"reproduce --help failed (code={help_proc.returncode}):\n"
        f"STDOUT:\n{help_proc.stdout}\nSTDERR:\n{help_proc.stderr}"
    )

    cmd = [sys.executable, "-m", "biotrialquant", "reproduce", "--offline"]
    output_root = REPO_ROOT / "outputs"
    if "--output-dir" in help_proc.stdout:
        cmd.extend(["--output-dir", str(tmp_path)])
        output_root = tmp_path
    elif "--out-dir" in help_proc.stdout:
        cmd.extend(["--out-dir", str(tmp_path)])
        output_root = tmp_path

    proc = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=180,
        check=False,
    )
    assert proc.returncode == 0, (
        f"CLI failed (code={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )

    model_csv = _find_single_artifact(output_root, "model_comparison.csv")
    with model_csv.open("r", encoding="utf-8", newline="") as handle:
        model_rows = list(csv.DictReader(handle))
    assert len(model_rows) >= 1
    assert model_rows[0]

    sweep_csv = _find_single_artifact(output_root, "megafund_sensitivity.csv")
    with sweep_csv.open("r", encoding="utf-8", newline="") as handle:
        sweep_rows = list(csv.DictReader(handle))
    assert len(sweep_rows) >= 1
    assert sweep_rows[0]

    summary_json = _find_single_artifact(output_root, "summary_metrics.json")
    payload = json.loads(summary_json.read_text(encoding="utf-8"))
    report = ReproduceSummaryReport.model_validate(payload)
    assert report.offline_mode is True
    assert report.snapshot_trial_count >= 200
    assert report.labeled_trajectory_count > 0
    assert len(report.model_evaluations) >= 1
    assert len(report.baseline_megafund) >= 1
    assert report.runtime_seconds > 0.0

    png_files = sorted(output_root.rglob("*.png"))
    assert len(png_files) >= 4, (
        f"Expected at least 4 PNG figures, found {len(png_files)}: {png_files}"
    )
    for png_path in png_files:
        raw = png_path.read_bytes()
        assert len(raw) > 1024, f"PNG figure {png_path} is unexpectedly small ({len(raw)} bytes)"
        assert raw[:8] == PNG_MAGIC, f"{png_path} does not have valid PNG magic bytes"
        img = mpimg.imread(png_path)
        assert img.ndim >= 2 and img.shape[0] > 0 and img.shape[1] > 0
