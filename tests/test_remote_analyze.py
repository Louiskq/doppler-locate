import json
import subprocess
from datetime import UTC, datetime

import numpy as np
import pytest
from scipy.io import wavfile

from doppler_locate import analyze as analyze_mod
from doppler_locate.analyze import AnalysisRequest, analyze
from doppler_locate.physics import dem as dem_mod
from doppler_locate.remote import Remote, RemoteError
from doppler_locate.search import HeightField

from .search_world import BBOX, GROUND, T0, metres
from .test_search_end_to_end import SR, synthesise


class FakeRun:
    def __init__(self, returncode=0, stdout="", stderr=""):
        self.calls, self.rc, self.out, self.err = [], returncode, stdout, stderr

    def __call__(self, args, **kw):
        self.calls.append(args)
        return subprocess.CompletedProcess(args, self.rc, self.out, self.err)


def test_remote_run_builds_a_quoted_ssh_command(monkeypatch):
    fake = FakeRun(stdout="ok\n")
    monkeypatch.setattr(subprocess, "run", fake)
    out = Remote("vm", "~/geo-locator", "~/.local/bin/uv").run(["fetch-adsb", "--bbox", "55,-4,56,-3", "--time", "a b; rm -rf /"])
    assert out == "ok\n"
    ssh = fake.calls[0]
    assert ssh[:4] == ["ssh", "-o", "BatchMode=yes", "vm"]
    assert ssh[4].startswith("cd ~/geo-locator && ~/.local/bin/uv run doppler-locate fetch-adsb")
    assert "'a b; rm -rf /'" in ssh[4]  # arguments are shell-quoted, never interpolated


def test_remote_errors_are_reported(monkeypatch):
    monkeypatch.setattr(subprocess, "run", FakeRun(returncode=3, stderr="boom"))
    with pytest.raises(RemoteError, match="boom"):
        Remote("vm").run(["x"])


def test_remote_fetch_copies_then_deletes_the_remote_file(monkeypatch, tmp_path):
    calls = []

    def run(args, **kw):
        calls.append(args)
        if args[0] == "scp":
            (tmp_path / "got.bin").write_bytes(b"12345")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(subprocess, "run", run)
    n = Remote("vm").fetch("/tmp/x.parquet", tmp_path / "got.bin")
    assert n == 5
    assert calls[0][0] == "scp" and calls[0][-2] == "vm:/tmp/x.parquet"
    assert calls[1][0] == "ssh" and "rm -f /tmp/x.parquet" in calls[1][-1]


def test_height_field_from_dem_adds_the_geoid(monkeypatch):
    class FakeDEM:
        def elevation(self, lat, lon):
            return 100.0 + 0.0 * np.asarray(lat)

    monkeypatch.setattr(dem_mod, "geoid_undulation", lambda lat, lon: np.full(np.shape(lat), 50.0))
    hf = HeightField.from_dem(FakeDEM(), (55.5, -3.6, 55.7, -3.4), 500.0)
    np.testing.assert_allclose(hf.h, 150.0)  # ellipsoidal = orthometric + geoid undulation
    assert hf.covers((55.5, -3.6, 55.7, -3.4))


def test_analyze_end_to_end_with_stubbed_data(world, monkeypatch, tmp_path):
    truth, distractors, _ = world
    wavfile.write(tmp_path / "rec.wav", SR, synthesise(truth, (143.0, 237.0, 331.0)))
    monkeypatch.setattr(analyze_mod, "_fetch_data", lambda *a, **k: (None, HeightField.constant(GROUND, BBOX), [{"stub": True}]))
    monkeypatch.setattr(analyze_mod, "tracks_from_table", lambda table: truth + distractors)
    t0 = datetime.fromtimestamp(T0, UTC).isoformat()
    req = AnalysisRequest(str(tmp_path / "rec.wav"), t0, "55.78,-3.60,56.02,-3.20", time_window="60s", fine_m=200.0)
    messages = []
    res, _summary = analyze(req, tmp_path / "out", None, messages.append)
    best = res.candidates[0]
    assert metres(best.lat, best.lon) < 400.0
    assert res.verdict in ("confident", "likely", "ambiguous")
    saved = json.loads((tmp_path / "out" / "analysis.json").read_text())
    assert saved["result"]["candidates"][0]["curves_explained"] >= 2
    assert "ODbL" in saved["adsb_license"] and saved["extraction"]["tracks"]
    assert saved["matching"] == "ridges" and saved["curves_used"] and "time_sigma_s" in saved["curves_used"][0]
    assert any("location search" in m for m in messages)
    assert (tmp_path / "out" / "map.html").exists() and (tmp_path / "out" / "match_curves.png").exists()
    assert saved["outputs"]["map"].endswith("map.html") and saved["limitations"] and saved["best_match_curves"]
