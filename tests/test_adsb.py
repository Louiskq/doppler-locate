import gzip
import http.server
import io
import json
import tarfile
import threading
from datetime import UTC, date, datetime, timedelta

import numpy as np
import pyarrow as pa
import pytest

from doppler_locate.adsb import (
    AdsbStore,
    PartsStream,
    Query,
    adsb_lol,
    ellipsoidal_height_m,
    expand_bbox,
    extract_from_stream,
    fetch_window,
    release_tag,
    tracks_from_table,
)
from doppler_locate.adsb import tracks as tracks_mod
from doppler_locate.physics import geodetic_to_ecef
from doppler_locate.timeutil import parse_bbox, parse_duration, parse_time

DAY = date(2026, 11, 14)
BASE = datetime(2026, 11, 14, tzinfo=UTC).timestamp()  # 1794614400.0
KT = 1852 / 3600


def point(off, lat, lon, alt=10000, gs=389.0, trk=90.0, flags=0, details=None, src="adsb_icao", geom=10300):
    return [off, lat, lon, alt, gs, trk, flags, 0, details, src, geom, 0, 250, 0.0]


def trace_file(icao, points, reg="G-TEST", typ="B738", base=BASE):
    body = {"icao": icao, "r": reg, "t": typ, "timestamp": base, "trace": points}
    return gzip.compress(json.dumps(body).encode())


def eastbound(icao, lat, lon0, lon1, t0_s, n, **kw):
    lons = np.linspace(lon0, lon1, n)
    return [point(t0_s + 5.0 * i, lat, float(lons[i]), **kw) for i in range(n)]


def make_tar(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        for name, data in members.items():
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


def day_members():
    t12 = 12 * 3600.0
    a = eastbound("aaaaa1", 55.9, -4.5, -2.5, t12, 125)  # 12:00:00 -> 12:10:20, inside the box
    a[0][8] = {"flight": "TEST123 "}
    a[60][8] = {"flight": "TEST456 "}
    a[10][6] = 1  # stale
    for i in range(3):  # on the ground at the start
        a[i][3] = "ground"
        a[i][10] = None
    return {
        "./heatmap/0.bin.ttf": b"\x00" * 5000,
        "./traces/a1/trace_full_aaaaa1.json": trace_file("aaaaa1", a),
        "./traces/b2/trace_full_bbbbb2.json": trace_file("bbbbb2", eastbound("bbbbb2", 40.0, -4.5, -2.5, t12, 125)),  # far away
        "./traces/c3/trace_full_ccccc3.json": trace_file("ccccc3", eastbound("ccccc3", 55.9, -4.5, -2.5, 3 * 3600.0, 125)),  # 09:00
        "./traces/d4/trace_full_ddddd4.json": trace_file("ddddd4", eastbound("ddddd4", 56.1, -6.0, -0.5, t12, 125), reg="G-DDDD", typ="C172"),  # crosses edge
    }


def test_extract_filters_by_time_and_area_and_keeps_edge_neighbours():
    tar = make_tar(day_members())
    q = Query(BASE + 12 * 3600 + 100, BASE + 12 * 3600 + 500, (55.0, -4.0, 56.8, -3.0))
    tbl = extract_from_stream(io.BytesIO(tar), q)
    icaos = set(tbl["icao"].to_pylist())
    assert icaos == {"aaaaa1", "ddddd4"}  # far-away and wrong-time aircraft are dropped
    t, lon, ic = (np.array(tbl[c].to_pylist()) for c in ("t", "lon", "icao"))
    d = ic == "ddddd4"
    assert t[d].min() < q.t_start + 1 or lon[d].min() < -4.0  # includes an outside neighbour at the edge
    inside = (lon[d] >= -4.0) & (lon[d] <= -3.0) & (t[d] >= q.t_start) & (t[d] <= q.t_end)
    assert inside.sum() > 5
    assert (~inside).sum() <= 2  # at most one neighbour per side


def test_stale_and_ground_points_dropped_and_callsign_forward_filled():
    tar = make_tar(day_members())
    q = Query(BASE + 12 * 3600, BASE + 12 * 3600 + 700, (55.0, -5.0, 56.8, -2.0))
    tbl = extract_from_stream(io.BytesIO(tar), q)
    a = tbl.filter(pa.array(np.array(tbl["icao"].to_pylist()) == "aaaaa1"))
    assert a.num_rows == 125 - 3 - 1  # 3 ground + 1 stale removed
    assert not any(a["on_ground"].to_pylist())
    assert all(f & 1 == 0 for f in a["flags"].to_pylist())
    t = np.array(a["t"].to_pylist())
    names = np.array(a["callsign"].to_pylist())
    assert set(names[t < BASE + 12 * 3600 + 5 * 60]) == {"TEST123"}
    assert set(names[t > BASE + 12 * 3600 + 5 * 60 + 5]) == {"TEST456"}
    assert set(a["reg"].to_pylist()) == {"G-TEST"} and set(a["type"].to_pylist()) == {"B738"}
    kept = extract_from_stream(io.BytesIO(tar), Query(q.t_start, q.t_end, q.bbox, drop_stale=False, drop_ground=False))
    assert kept.filter(pa.array(np.array(kept["icao"].to_pylist()) == "aaaaa1")).num_rows == 125


def test_corrupt_member_is_skipped_not_fatal():
    members = day_members()
    members["./traces/e5/trace_full_eeeee5.json"] = b"not json at all"
    tbl = extract_from_stream(io.BytesIO(make_tar(members)), Query(BASE + 43000, BASE + 44000, (55, -5, 57, -2)))
    assert "aaaaa1" in set(tbl["icao"].to_pylist())


# ---------- HTTP parts with resume ----------


class Server:
    """Serves named blobs with Range support; optionally drops the connection mid-body once."""

    def __init__(self, blobs: dict[str, bytes], drop_first_request=False):
        self.blobs, self.drop, self.requests, self._dropped = blobs, drop_first_request, [], set()
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):  # silence
                pass

            def do_GET(self):
                name = self.path.lstrip("/")
                outer.requests.append((name, self.headers.get("Range")))
                data = outer.blobs.get(name)
                if data is None:
                    self.send_error(404)
                    return
                start = 0
                rng = self.headers.get("Range")
                if rng:
                    start = int(rng.split("=")[1].split("-")[0])
                body = data[start:]
                self.send_response(206 if rng else 200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if outer.drop and name not in outer._dropped and len(body) > 100:
                    outer._dropped.add(name)
                    self.wfile.write(body[: len(body) // 2])
                    self.wfile.flush()
                    self.connection.close()
                    return
                self.wfile.write(body)

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def close(self):
        self.httpd.shutdown()


def split(data: bytes, k: int):
    cut = [len(data) * i // k for i in range(k + 1)]
    return [data[cut[i] : cut[i + 1]] for i in range(k)]


def test_parts_stream_concatenates_and_resumes_after_dropped_connections():
    payload = np.random.default_rng(0).bytes(300_000)
    p1, p2 = split(payload, 2)
    srv = Server({"x.aa": p1, "x.ab": p2}, drop_first_request=True)
    try:
        s = PartsStream([f"{srv.base}/x.aa", f"{srv.base}/x.ab"], sleep=lambda _: None)
        out = bytearray()
        while chunk := s.read(7000):
            out += chunk
    finally:
        srv.close()
    assert bytes(out) == payload
    assert s.resumes >= 2  # each part was cut once and resumed with a Range request
    assert any(r is not None for _, r in srv.requests)


def test_parts_stream_fails_fast_on_404():
    srv = Server({})
    try:
        s = PartsStream([f"{srv.base}/missing.aa"], sleep=lambda _: None)
        with pytest.raises(Exception, match="404"):
            s.read(10)
    finally:
        srv.close()
    assert len(srv.requests) == 1  # a missing part is not retried


# ---------- fetch_window with cache ----------


@pytest.fixture
def served_days(monkeypatch):
    t23 = 23 * 3600.0 + 1800
    members = day_members()
    members["./traces/g7/trace_full_ggggg7.json"] = trace_file(
        "ggggg7", eastbound("ggggg7", 55.9, -4.0, -3.0, t23, 60)
    )
    day1 = make_tar(members)
    # day 2: aircraft that continues past midnight (timestamps are per-file offsets)
    next_base = BASE + 86400
    f = {"./traces/f6/trace_full_fffff6.json": trace_file("fffff6", eastbound("fffff6", 55.9, -4.0, -3.0, 600.0, 60), base=next_base)}
    day2 = make_tar({"./heatmap/0.bin.ttf": b"0" * 100, **f})
    srv = Server({"d1.aa": split(day1, 2)[0], "d1.ab": split(day1, 2)[1], "d2.aa": day2})

    def fake_list_parts(day, instance="prod-0"):
        if day == DAY:
            return [adsb_lol.Part("d1.aa", f"{srv.base}/d1.aa", len(split(day1, 2)[0])), adsb_lol.Part("d1.ab", f"{srv.base}/d1.ab", len(split(day1, 2)[1]))]
        if day == DAY + timedelta(days=1):
            return [adsb_lol.Part("d2.aa", f"{srv.base}/d2.aa", len(day2))]
        raise adsb_lol.ReleaseNotFound("none")

    monkeypatch.setattr(adsb_lol, "list_parts", fake_list_parts)
    yield srv
    srv.close()


def test_fetch_window_downloads_once_and_reuses_a_covering_cache(served_days, tmp_path):
    store = AdsbStore(tmp_path)
    t0 = datetime(2026, 11, 14, 12, 0, tzinfo=UTC)
    box = (55.5, -4.0, 56.3, -3.0)
    big, info = fetch_window(t0, t0 + timedelta(minutes=12), box, margin_km=30, store=store)
    assert info[0]["downloaded"] and {"aaaaa1", "ddddd4"} <= set(big["icao"].to_pylist())
    n_requests = len(served_days.requests)
    # a narrower request is served from the cache (no new HTTP requests) and is filtered
    small, info2 = fetch_window(t0 + timedelta(minutes=2), t0 + timedelta(minutes=6), box, margin_km=10, store=store)
    assert not info2[0]["downloaded"] and len(served_days.requests) == n_requests
    assert 0 < small.num_rows < big.num_rows
    assert min(small["t"].to_pylist()) >= (t0 + timedelta(minutes=2)).timestamp()
    # a request outside the cached window must download again
    _, info3 = fetch_window(t0 - timedelta(hours=5), t0 - timedelta(hours=4, minutes=50), box, margin_km=10, store=store)
    assert info3[0]["downloaded"]
    meta = json.loads(next((tmp_path / "adsb").rglob("*.json")).read_text())
    assert meta["release_tag"] == release_tag(DAY, "prod-0") and "ODbL" in meta["license"]


def test_fetch_window_spans_utc_midnight(served_days, tmp_path):
    store = AdsbStore(tmp_path)
    start = datetime(2026, 11, 14, 23, 25, tzinfo=UTC)
    tbl, info = fetch_window(start, start + timedelta(minutes=60), (55.5, -4.5, 56.3, -2.5), margin_km=10, store=store)
    assert [d["day"] for d in info] == ["2026-11-14", "2026-11-15"]
    assert {"ggggg7", "fffff6"} <= set(tbl["icao"].to_pylist())


def test_unknown_release_is_a_clear_error(served_days, tmp_path):
    t = datetime(2026, 11, 20, 12, tzinfo=UTC)
    with pytest.raises(adsb_lol.ReleaseNotFound):
        fetch_window(t, t + timedelta(minutes=5), (55, -4, 56, -3), store=AdsbStore(tmp_path))


# ---------- tracks ----------


def table_for(points_by_icao, **kw):
    q = Query(BASE, BASE + 86400, (-90, -180, 90, 180), **kw)
    members = {f"./traces/{i[-2:]}/trace_full_{i}.json": trace_file(i, pts) for i, pts in points_by_icao.items()}
    return extract_from_stream(io.BytesIO(make_tar(members)), q)


def test_tracks_use_si_units_and_geometric_altitude():
    pts = eastbound("aaaaa1", 55.9, -4.5, -3.5, 43200.0, 40, alt=10000, geom=10300, gs=389.0, trk=90.0)
    (tr,) = tracks_from_table(table_for({"aaaaa1": pts}))
    assert tr.meta["alt_source"] == "geom" and tr.icao == "aaaaa1"
    lat, lon, h = 55.9, -4.5, 10300 * 0.3048
    np.testing.assert_allclose(tr.pos[0], geodetic_to_ecef(lat, lon, h), atol=1e-6)
    assert np.linalg.norm(tr.vel[0]) == pytest.approx(389.0 * KT, rel=1e-9)  # kt -> m/s
    assert tr.t[0] == pytest.approx(BASE + 43200.0)


def test_missing_geometric_altitude_is_filled_from_the_baro_offset():
    pts = eastbound("aaaaa1", 55.9, -4.5, -3.5, 43200.0, 40, alt=10000, geom=10300)
    for p in pts[10:20]:
        p[10] = None  # geometric altitude missing for a stretch
    t = np.arange(40.0)
    h, src, frac = ellipsoidal_height_m(
        [p[3] for p in pts], [np.nan if p[10] is None else p[10] for p in pts], np.full(40, 55.9), np.full(40, -4.0), t
    )
    assert src == "geom_filled" and frac == pytest.approx(30 / 40)
    np.testing.assert_allclose(h, 10300 * 0.3048)  # constant offset of +300 ft carried over the hole


def test_no_geometric_altitude_falls_back_to_baro_plus_geoid_and_says_so(monkeypatch):
    monkeypatch.setattr(tracks_mod, "geoid_undulation", lambda lat, lon: 50.0)
    pts = eastbound("aaaaa1", 55.9, -4.5, -3.5, 43200.0, 40, alt=10000, geom=None)
    (tr,) = tracks_from_table(table_for({"aaaaa1": pts}))
    assert tr.meta["alt_source"] == "baro+geoid"
    assert tr.pos.shape == (40, 3)
    lat0, lon0 = 55.9, -4.5
    np.testing.assert_allclose(tr.pos[0], geodetic_to_ecef(lat0, lon0, 10000 * 0.3048 + 50.0), atol=1e-6)


def test_source_filter_and_long_gaps():
    a = eastbound("aaaaa1", 55.9, -4.5, -3.5, 43200.0, 40)
    for p in a[20:]:
        p[0] += 300.0  # a 300 s hole in the middle
    m = eastbound("mmmmm2", 55.9, -4.5, -3.5, 43200.0, 40, src="tisb_other")
    trs = tracks_from_table(table_for({"aaaaa1": a, "mmmmm2": m}))
    assert [t.icao for t in trs] == ["aaaaa1"]  # tisb_other excluded by default
    assert tracks_from_table(table_for({"aaaaa1": a, "mmmmm2": m}), allowed_sources=None).__len__() == 2
    tr = trs[0]
    assert (~tr.seg_ok).sum() == 1  # exactly the gap segment is unusable
    _, _, ok = tr.evaluate([BASE + 43200 + 50.0, BASE + 43200 + 19 * 5 + 150.0])
    assert ok.tolist() == [True, False]


# ---------- helpers ----------


def test_time_duration_bbox_parsers():
    assert parse_time("2026-11-14T12:00Z") == datetime(2026, 11, 14, 12, tzinfo=UTC)
    assert parse_time("2026-11-14T13:00+01:00") == datetime(2026, 11, 14, 12, tzinfo=UTC)
    assert parse_time("2026-11-14T12:00") == datetime(2026, 11, 14, 12, tzinfo=UTC)
    assert parse_duration("30m") == 1800 and parse_duration("1.5h") == 5400 and parse_duration("90s") == 90
    assert parse_bbox("55.5,-4,56.5,-2") == (55.5, -4.0, 56.5, -2.0)
    for bad in ("abc", "30", "5x"):
        with pytest.raises(ValueError):
            parse_duration(bad)
    for bad in ("1,2,3", "56,-4,55,-2", "100,0,101,1"):
        with pytest.raises(ValueError):
            parse_bbox(bad)


def test_expand_bbox_margin():
    s, w, n, e = expand_bbox((55.0, -4.0, 56.0, -3.0), 40.0)
    assert s == pytest.approx(55.0 - 40 / 111.2) and n == pytest.approx(56.0 + 40 / 111.2)
    assert -4.0 - w > 0.6 and e + 3.0 > 0.6  # 40 km of longitude at 56 N is ~0.65 deg
    assert expand_bbox((-89.9, 0, 89.9, 10), 500)[0] == -90.0  # clamped


@pytest.mark.network
def test_real_release_listing():
    parts = adsb_lol.list_parts(date(2026, 11, 14))
    assert [p.name.rsplit(".", 1)[-1] for p in parts] == ["aa", "ab"]
    assert all(p.size and p.size > 5e8 for p in parts)
    assert parts[0].url.startswith("https://github.com/adsblol/globe_history_2026/releases/download/")


def test_cache_miss_widens_the_extraction_so_nearby_requests_hit(served_days, tmp_path):
    store = AdsbStore(tmp_path)
    t0 = datetime(2026, 11, 14, 12, 0, tzinfo=UTC)
    box = (55.5, -4.0, 56.3, -3.0)
    first, info1 = fetch_window(t0, t0 + timedelta(minutes=10), box, margin_km=20, store=store)
    assert info1[0]["downloaded"]
    n = len(served_days.requests)
    # 40 minutes later: outside the first request, inside the widened extraction
    _, info2 = fetch_window(t0 + timedelta(minutes=40), t0 + timedelta(minutes=50), box, margin_km=20, store=store)
    assert not info2[0]["downloaded"] and len(served_days.requests) == n
    assert max(first["t"].to_pylist()) <= (t0 + timedelta(minutes=10)).timestamp()  # still returns only what was asked
