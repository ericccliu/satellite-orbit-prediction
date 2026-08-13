"""Offline tests for deterministic multi-constellation TLE selection."""

import hashlib
import json
from pathlib import Path

from data_acquisition import TLEParser
from prepare_tle_benchmark import (
    Candidate,
    prepare_benchmark_subset,
    select_group_candidates,
)


GROUP_A = """ONEWEB-0012
1 44057U 19010A   26220.46310014  .00000957  00000+0  24695-2 0  9990
2 44057  87.9083 218.3985 0001750  99.2723 260.8606 13.16590525358447
ONEWEB-0010
1 44058U 19010B   26220.48842329 -.00000012  00000+0 -65397-4 0  9992
2 44058  87.9085 218.3904 0002451  87.4303 272.7108 13.16594993358490
ONEWEB-0008
1 44059U 19010C   26220.43775129  .00000109  00000+0  25056-3 0  9993
2 44059  87.9082 218.3957 0001692  83.2984 276.8340 13.16593656358602
"""

GROUP_B = """KUIPER-00008
1 63724U 25088A   26220.47555963  .00001729  00000+0  25577-3 0  9998
2 63724  51.8990 136.8113 0000862  80.8027 279.3032 14.79933288 70524
KUIPER-00009
1 63725U 25088B   26220.24995248  .00003485  00000+0  24452-3 0  9990
2 63725  51.9015 153.6478 0000851   2.6249 357.4729 15.07633725 70268
"""


def _sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _snapshot(tmp_path: Path) -> Path:
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    groups = {}
    for group, text in (("oneweb", GROUP_A), ("kuiper", GROUP_B)):
        payload = text.encode("utf-8")
        path = snapshot / f"{group}.tle"
        path.write_bytes(payload)
        groups[group] = {
            "file": path.name,
            "sha256": _sha(payload),
            "satellite_count": len(TLEParser.parse_tle_string(text)),
        }
    manifest = {
        "schema_version": 1,
        "snapshot_id": "fixture",
        "groups": groups,
        "failed_groups": {},
    }
    manifest_bytes = (
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    (snapshot / "manifest.json").write_bytes(manifest_bytes)
    (snapshot / "manifest.sha256").write_text(
        f"{_sha(manifest_bytes)}  manifest.json\n", encoding="ascii"
    )
    return snapshot


def test_selection_is_deterministic_and_preserves_constellation_identity(tmp_path):
    snapshot = _snapshot(tmp_path)
    outputs = []
    for suffix in ("a", "b"):
        tle_path = tmp_path / f"selected_{suffix}.tle"
        manifest_path = tmp_path / f"selected_{suffix}.json"
        manifest = prepare_benchmark_subset(
            snapshot,
            ["oneweb", "kuiper"],
            per_group=2,
            start_time_utc="2026-08-09T02:15:00Z",
            max_tle_age_hours=72.0,
            output_tle=tle_path,
            output_manifest=manifest_path,
        )
        outputs.append((tle_path.read_bytes(), manifest_path.read_bytes(), manifest))

    assert outputs[0][0] == outputs[1][0]
    assert outputs[0][1] == outputs[1][1]
    assert outputs[0][2]["total_satellites"] == 4
    parsed = TLEParser.parse_tle_string(outputs[0][0].decode("utf-8"))
    assert len(parsed) == 4
    assert sum(name.startswith("oneweb::") for name in parsed) == 2
    assert sum(name.startswith("kuiper::") for name in parsed) == 2


def test_selection_rejects_a_tampered_source_file(tmp_path):
    snapshot = _snapshot(tmp_path)
    source = snapshot / "oneweb.tle"
    source.write_text(source.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    try:
        prepare_benchmark_subset(
            snapshot,
            ["oneweb"],
            per_group=1,
            start_time_utc="2026-08-09T02:15:00Z",
            max_tle_age_hours=72.0,
            output_tle=tmp_path / "selected.tle",
            output_manifest=tmp_path / "selected.json",
        )
    except ValueError as exc:
        assert "hash mismatch" in str(exc)
    else:  # pragma: no cover - assertion guard
        raise AssertionError("Tampered snapshot source was accepted")


def test_equal_altitude_shell_uses_raan_diversity_instead_of_norad_order():
    candidates = [
        Candidate(
            group="example",
            name=f"SAT-{index}",
            line1="line1",
            line2="line2",
            norad_id=f"{index:05d}",
            epoch_utc="2026-08-09T00:00:00Z",
            tle_age_hours=2.0,
            inclination_deg=90.0,
            raan_deg=float(raan),
            eccentricity=0.0,
            mean_motion_rev_day=14.0,
            altitude_km=1200.0,
        )
        for index, raan in enumerate(range(0, 360, 10), start=1)
    ]

    selected, diagnostics = select_group_candidates(
        candidates,
        per_group=3,
        max_tle_age_hours=72.0,
    )

    assert diagnostics["candidate_pool_size"] == len(candidates)
    selected_raan = sorted(candidate.raan_deg for candidate in selected)
    circular_gaps = [
        (selected_raan[(index + 1) % 3] - selected_raan[index]) % 360.0
        for index in range(3)
    ]
    assert min(circular_gaps) >= 90.0
