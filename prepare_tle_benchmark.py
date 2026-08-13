"""Prepare a deterministic, provenance-bearing subset from a TLE snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from config import logger
from data_acquisition import TLEParser


EARTH_MU_KM3_S2 = 398600.4418
EARTH_EQUATORIAL_RADIUS_KM = 6378.137
SELECTION_ALGORITHM = "median_shell_raan_maximin_v3"


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _parse_utc(value: str) -> datetime:
    text = str(value).strip()
    if not text:
        raise ValueError("UTC timestamp must not be empty")
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    parsed = datetime.fromisoformat(text)
    if parsed.tzinfo is None:
        raise ValueError("UTC timestamp must include an explicit offset")
    return parsed.astimezone(timezone.utc)


def _canonical_utc(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _tle_epoch(line1: str) -> datetime:
    raw = line1[18:32].strip()
    if len(raw) < 5:
        raise ValueError(f"Invalid TLE epoch: {raw!r}")
    short_year = int(raw[:2])
    year = 2000 + short_year if short_year < 57 else 1900 + short_year
    day_of_year = float(raw[2:])
    return datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(
        days=day_of_year - 1.0
    )


def _parse_tle_records(text: str) -> list[tuple[str, str, str]]:
    lines = [line.rstrip() for line in text.splitlines() if line.strip()]
    records: list[tuple[str, str, str]] = []
    cursor = 0
    while cursor < len(lines):
        if lines[cursor].lstrip().startswith(("1 ", "2 ")):
            raise ValueError("TLE snapshot must use three-line records with satellite names")
        if cursor + 2 >= len(lines):
            raise ValueError("TLE snapshot ends with an incomplete record")
        name = lines[cursor].strip()
        line1 = lines[cursor + 1].strip()
        line2 = lines[cursor + 2].strip()
        if not line1.startswith("1 ") or not line2.startswith("2 "):
            raise ValueError(f"Malformed TLE record near {name!r}")
        records.append((name, line1, line2))
        cursor += 3
    return records


@dataclass(frozen=True)
class Candidate:
    group: str
    name: str
    line1: str
    line2: str
    norad_id: str
    epoch_utc: str
    tle_age_hours: float
    inclination_deg: float
    raan_deg: float
    eccentricity: float
    mean_motion_rev_day: float
    altitude_km: float


def _candidate(
    group: str,
    record: tuple[str, str, str],
    start_utc: datetime,
) -> Candidate:
    name, line1, line2 = record
    epoch = _tle_epoch(line1)
    mean_motion = float(line2[52:63])
    mean_motion_rad_s = mean_motion * 2.0 * math.pi / 86400.0
    semi_major_axis = (EARTH_MU_KM3_S2 / mean_motion_rad_s**2) ** (1.0 / 3.0)
    return Candidate(
        group=group,
        name=name,
        line1=line1,
        line2=line2,
        norad_id=line1[2:7].strip(),
        epoch_utc=_canonical_utc(epoch),
        tle_age_hours=(start_utc - epoch).total_seconds() / 3600.0,
        inclination_deg=float(line2[8:16]),
        raan_deg=float(line2[17:25]) % 360.0,
        eccentricity=float(f"0.{line2[26:33].strip()}"),
        mean_motion_rev_day=mean_motion,
        altitude_km=semi_major_axis - EARTH_EQUATORIAL_RADIUS_KM,
    )


def _circular_separation_deg(left: float, right: float) -> float:
    difference = abs(left - right) % 360.0
    return min(difference, 360.0 - difference)


def select_group_candidates(
    candidates: list[Candidate],
    *,
    per_group: int,
    max_tle_age_hours: float,
) -> tuple[list[Candidate], dict[str, Any]]:
    """Select one representative shell with RAAN diversity, deterministically."""
    if per_group <= 0:
        raise ValueError("per_group must be positive")
    fresh = [
        candidate
        for candidate in candidates
        if 0.0 <= candidate.tle_age_hours <= max_tle_age_hours
    ]
    if len(fresh) < per_group:
        raise ValueError(
            f"Only {len(fresh)} candidates satisfy 0 <= TLE age <= "
            f"{max_tle_age_hours:g} h; need {per_group}"
        )

    altitudes = sorted(candidate.altitude_km for candidate in fresh)
    middle = len(altitudes) // 2
    median_altitude = (
        altitudes[middle]
        if len(altitudes) % 2
        else 0.5 * (altitudes[middle - 1] + altitudes[middle])
    )
    minimum_pool_size = min(len(fresh), max(per_group * 8, per_group))
    ranked = sorted(
        fresh,
        key=lambda candidate: (
            abs(candidate.altitude_km - median_altitude),
            candidate.norad_id,
        ),
    )
    # Include every altitude tie at the pool boundary. Large operational
    # shells often contain hundreds of satellites at the same nominal height;
    # truncating that tie by NORAD ID would silently collapse RAAN diversity.
    altitude_cutoff = max(
        5.0,
        abs(ranked[minimum_pool_size - 1].altitude_km - median_altitude),
    )
    pool = [
        candidate
        for candidate in ranked
        if abs(candidate.altitude_km - median_altitude) <= altitude_cutoff + 1e-9
    ]

    selected = [pool[0]]
    while len(selected) < per_group:
        remaining = [candidate for candidate in pool if candidate not in selected]
        next_candidate = min(
            remaining,
            key=lambda candidate: (
                -min(
                    _circular_separation_deg(candidate.raan_deg, chosen.raan_deg)
                    for chosen in selected
                ),
                abs(candidate.altitude_km - median_altitude),
                candidate.norad_id,
            ),
        )
        selected.append(next_candidate)

    selected.sort(key=lambda candidate: (candidate.raan_deg, candidate.norad_id))
    diagnostics = {
        "source_candidates": len(candidates),
        "fresh_candidates": len(fresh),
        "candidate_pool_minimum_size": minimum_pool_size,
        "candidate_pool_size": len(pool),
        "candidate_pool_altitude_half_band_km": altitude_cutoff,
        "fresh_median_altitude_km": median_altitude,
    }
    return selected, diagnostics


def _load_snapshot_manifest(snapshot_dir: Path) -> tuple[dict[str, Any], str]:
    manifest_path = snapshot_dir / "manifest.json"
    hash_path = snapshot_dir / "manifest.sha256"
    if not manifest_path.is_file() or not hash_path.is_file():
        raise FileNotFoundError(
            f"Snapshot must contain manifest.json and manifest.sha256: {snapshot_dir}"
        )
    manifest_bytes = manifest_path.read_bytes()
    actual_hash = _sha256_bytes(manifest_bytes)
    expected_hash = hash_path.read_text(encoding="ascii").split()[0].lower()
    if actual_hash != expected_hash:
        raise ValueError("Snapshot manifest SHA256 does not match manifest.sha256")
    manifest = json.loads(manifest_bytes)
    if manifest.get("schema_version") != 1 or not isinstance(manifest.get("groups"), dict):
        raise ValueError("Unsupported or malformed TLE snapshot manifest")
    return manifest, actual_hash


def prepare_benchmark_subset(
    snapshot_dir: Path,
    groups: list[str],
    *,
    per_group: int,
    start_time_utc: str,
    max_tle_age_hours: float,
    output_tle: Path,
    output_manifest: Path,
) -> dict[str, Any]:
    if len(set(groups)) != len(groups):
        raise ValueError("groups must not contain duplicates")
    if not groups:
        raise ValueError("At least one group is required")
    if not math.isfinite(max_tle_age_hours) or max_tle_age_hours <= 0:
        raise ValueError("max_tle_age_hours must be finite and positive")

    start_utc = _parse_utc(start_time_utc)
    snapshot, snapshot_hash = _load_snapshot_manifest(snapshot_dir)
    selected_all: list[Candidate] = []
    selected_groups: dict[str, Any] = {}
    seen_norad_ids: set[str] = set()

    for group in groups:
        record = snapshot["groups"].get(group)
        if not isinstance(record, dict):
            failure = (snapshot.get("failed_groups") or {}).get(group)
            suffix = f"; archived failure: {failure}" if failure else ""
            raise ValueError(f"Snapshot has no successful group {group!r}{suffix}")
        source_path = snapshot_dir / str(record.get("file", ""))
        if not source_path.is_file():
            raise FileNotFoundError(f"Archived group file is missing: {source_path}")
        source_bytes = source_path.read_bytes()
        source_hash = _sha256_bytes(source_bytes)
        if source_hash != str(record.get("sha256", "")).lower():
            raise ValueError(f"Archived group hash mismatch: {group}")
        source_text = source_bytes.decode("utf-8")
        parsed = TLEParser.parse_tle_string(source_text)
        records = _parse_tle_records(source_text)
        if len(parsed) != len(records) or len(records) != int(record.get("satellite_count", -1)):
            raise ValueError(f"Archived group count/validation mismatch: {group}")

        candidates = [_candidate(group, item, start_utc) for item in records]
        selected, diagnostics = select_group_candidates(
            candidates,
            per_group=per_group,
            max_tle_age_hours=max_tle_age_hours,
        )
        overlap = seen_norad_ids.intersection(candidate.norad_id for candidate in selected)
        if overlap:
            raise ValueError(f"Selected NORAD IDs overlap across groups: {sorted(overlap)}")
        seen_norad_ids.update(candidate.norad_id for candidate in selected)
        selected_all.extend(selected)
        selected_groups[group] = {
            "source_file": str(record["file"]),
            "source_sha256": source_hash,
            **diagnostics,
            "selected": [
                {
                    key: value
                    for key, value in asdict(candidate).items()
                    if key not in {"line1", "line2", "group"}
                }
                for candidate in selected
            ],
        }

    tle_text = "".join(
        f"{candidate.group}::{candidate.name}\n{candidate.line1}\n{candidate.line2}\n"
        for candidate in selected_all
    )
    tle_bytes = tle_text.encode("utf-8")
    output_tle.parent.mkdir(parents=True, exist_ok=True)
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    output_tle.write_bytes(tle_bytes)

    selection_manifest: dict[str, Any] = {
        "schema_version": 1,
        "selection_algorithm": SELECTION_ALGORITHM,
        "scope": "TLE-seeded numerical-propagator surrogate experiment; not orbit truth",
        "source_snapshot_id": snapshot.get("snapshot_id"),
        "source_manifest_sha256": snapshot_hash,
        "start_time_utc": _canonical_utc(start_utc),
        "max_tle_age_hours": float(max_tle_age_hours),
        "groups": groups,
        "satellites_per_group": int(per_group),
        "total_satellites": len(selected_all),
        "constellation_id_contract": "satellite name prefix before '::'",
        "selected_groups": selected_groups,
        "output_tle_sha256": _sha256_bytes(tle_bytes),
    }
    output_manifest.write_text(
        json.dumps(selection_manifest, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    return selection_manifest


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Select a deterministic multi-constellation benchmark TLE subset"
    )
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--groups", nargs="+", required=True)
    parser.add_argument("--per-group", type=int, default=3)
    parser.add_argument("--start-time-utc", required=True)
    parser.add_argument("--max-tle-age-hours", type=float, default=72.0)
    parser.add_argument("--output-tle", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    args = parser.parse_args()
    try:
        manifest = prepare_benchmark_subset(
            args.snapshot,
            list(args.groups),
            per_group=args.per_group,
            start_time_utc=args.start_time_utc,
            max_tle_age_hours=args.max_tle_age_hours,
            output_tle=args.output_tle,
            output_manifest=args.output_manifest,
        )
    except Exception as exc:
        logger.error("TLE benchmark selection failed: %s", exc)
        return 1
    logger.info(
        "Prepared %s satellites from %s groups; TLE sha256=%s",
        manifest["total_satellites"],
        len(manifest["groups"]),
        manifest["output_tle_sha256"],
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
