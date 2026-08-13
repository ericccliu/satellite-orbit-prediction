"""Archive immutable, fully validated CelesTrak TLE snapshots."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from config import logger
from data_acquisition import TLEParser


DEFAULT_GROUPS = (
    "starlink",
    "oneweb",
    "iridium-NEXT",
    "globalstar",
    "orbcomm",
    "kuiper",
    "qianfan",
    "hulianwang",
    "gps-ops",
    "glo-ops",
    "galileo",
    "beidou",
)
BASE_URL = "https://celestrak.org/NORAD/elements/gp.php"
_SAFE_NAME = re.compile(r"[^A-Za-z0-9._-]+")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _atomic_write(path: Path, value: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except Exception:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def _tle_epoch(line1: str) -> datetime:
    raw = line1[18:32].strip()
    if len(raw) < 5:
        raise ValueError(f"TLE epoch field is invalid: {raw!r}")
    short_year = int(raw[:2])
    year = 2000 + short_year if short_year < 57 else 1900 + short_year
    day_of_year = float(raw[2:])
    return datetime(year, 1, 1, tzinfo=timezone.utc) + timedelta(
        days=day_of_year - 1.0
    )


def _decode_tle(payload: bytes) -> str:
    try:
        return payload.decode("utf-8")
    except UnicodeDecodeError:
        return payload.decode("ascii")


def _validate_payload(payload: bytes) -> dict[str, object]:
    text = _decode_tle(payload)
    parsed = TLEParser.parse_tle_string(text)
    line1_records = [line.strip() for line in text.splitlines() if line.startswith("1 ")]
    line2_count = sum(1 for line in text.splitlines() if line.startswith("2 "))
    if not parsed or len(line1_records) != line2_count or len(parsed) != len(line1_records):
        raise ValueError(
            "response does not contain one uniquely parsed, checksum-valid TLE pair "
            f"per record: parsed={len(parsed)}, line1={len(line1_records)}, "
            f"line2={line2_count}"
        )

    norad_ids = sorted({line[2:7].strip() for line in line1_records})
    if len(norad_ids) != len(line1_records):
        raise ValueError("response contains duplicate NORAD catalogue IDs")
    epochs = [_tle_epoch(line) for line in line1_records]
    return {
        "satellite_count": len(line1_records),
        "norad_ids": norad_ids,
        "tle_epoch_min_utc": min(epochs).isoformat(),
        "tle_epoch_max_utc": max(epochs).isoformat(),
    }


def _fetch_group(group: str, timeout_seconds: float, attempts: int = 3):
    url = f"{BASE_URL}?{urlencode({'GROUP': group, 'FORMAT': 'tle'})}"
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        request = Request(
            url,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "satellite-orbit-prediction-tle-archiver/1"
                )
            },
        )
        try:
            with urlopen(request, timeout=timeout_seconds) as response:
                payload = response.read()
                headers = {
                    key.lower(): value
                    for key, value in response.headers.items()
                    if key.lower() in {
                        "date",
                        "etag",
                        "last-modified",
                        "content-type",
                    }
                }
                return url, payload, headers
        except HTTPError as exc:
            last_error = exc
            if exc.code in {400, 401, 403, 404}:
                break
            if attempt < attempts:
                time.sleep(float(attempt))
        except (URLError, TimeoutError, OSError) as exc:
            last_error = exc
            if attempt < attempts:
                time.sleep(float(attempt))
    raise RuntimeError(f"failed to fetch {group!r} after {attempts} attempts") from last_error


def _git_revision() -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    revision = result.stdout.strip()
    return revision or None


def archive_snapshot(
    groups: list[str],
    output_root: Path,
    timeout_seconds: float,
    resume_snapshot: Path | None = None,
) -> Path:
    if resume_snapshot is None:
        started = datetime.now(timezone.utc)
        snapshot_id = started.strftime("%Y%m%dT%H%M%SZ")
        snapshot_dir = output_root / snapshot_id
        if snapshot_dir.exists():
            raise FileExistsError(f"snapshot directory already exists: {snapshot_dir}")
        snapshot_dir.mkdir(parents=True)
        manifest: dict[str, object] = {
            "schema_version": 1,
            "snapshot_id": snapshot_id,
            "started_at_utc": started.isoformat(),
            "source": "CelesTrak GP",
            "base_url": BASE_URL,
            "git_revision": _git_revision(),
            "requested_groups": groups,
            "groups": {},
        }
    else:
        snapshot_dir = resume_snapshot
        manifest_path = snapshot_dir / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"resume snapshot has no manifest: {snapshot_dir}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema_version") != 1 or not isinstance(
            manifest.get("groups"), dict
        ):
            raise ValueError(f"unsupported resume manifest: {manifest_path}")
        requested_groups = list(manifest.get("requested_groups") or [])
        for group in groups:
            if group not in requested_groups:
                requested_groups.append(group)
        manifest["requested_groups"] = requested_groups
        logger.info("Resuming TLE snapshot %s", snapshot_dir)

    archived_groups = manifest["groups"]
    if not isinstance(archived_groups, dict):
        raise ValueError("manifest groups must be an object")
    failures: dict[str, str] = dict(manifest.get("failed_groups") or {})
    total_satellites = 0
    for group, record in archived_groups.items():
        if not isinstance(record, dict):
            raise ValueError(f"manifest group record is invalid: {group!r}")
        filename = record.get("file")
        path = snapshot_dir / str(filename)
        payload = path.read_bytes()
        if _sha256_bytes(payload) != record.get("sha256"):
            raise ValueError(f"archived file hash mismatch while resuming: {path}")
        validation = _validate_payload(payload)
        if int(validation["satellite_count"]) != int(record.get("satellite_count", -1)):
            raise ValueError(f"archived satellite count mismatch while resuming: {path}")
        total_satellites += int(validation["satellite_count"])

    for group in groups:
        if group in archived_groups:
            logger.info("Resume verified existing group %s; skipping download", group)
            failures.pop(group, None)
            continue
        safe_name = _SAFE_NAME.sub("_", group).strip("._")
        if not safe_name:
            raise ValueError(f"group has no safe filename: {group!r}")
        try:
            url, payload, headers = _fetch_group(group, timeout_seconds)
            validation = _validate_payload(payload)
            filename = f"{safe_name}.tle"
            _atomic_write(snapshot_dir / filename, payload)
            retrieved = datetime.now(timezone.utc).isoformat()
            group_manifest = {
                "request_url": url,
                "retrieved_at_utc": retrieved,
                "file": filename,
                "bytes": len(payload),
                "sha256": _sha256_bytes(payload),
                "response_headers": headers,
                **validation,
            }
            manifest["groups"][group] = group_manifest  # type: ignore[index]
            total_satellites += int(validation["satellite_count"])
            failures.pop(group, None)
            logger.info(
                "Archived %s: %s satellites, sha256=%s",
                group,
                validation["satellite_count"],
                group_manifest["sha256"],
            )
        except Exception as exc:
            failures[group] = f"{type(exc).__name__}: {exc}"
            logger.exception("Failed to archive CelesTrak group %s", group)

    manifest.update(
        {
            "completed_at_utc": datetime.now(timezone.utc).isoformat(),
            "successful_group_count": len(groups) - len(failures),
            "failed_groups": failures,
            "total_satellites": total_satellites,
        }
    )
    manifest_bytes = (
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")
    _atomic_write(snapshot_dir / "manifest.json", manifest_bytes)
    manifest_hash = _sha256_bytes(manifest_bytes)
    _atomic_write(
        snapshot_dir / "manifest.sha256",
        f"{manifest_hash}  manifest.json\n".encode("ascii"),
    )
    if failures:
        raise RuntimeError(
            f"snapshot {snapshot_dir} is incomplete; failed groups: {sorted(failures)}"
        )
    logger.info(
        "Completed immutable TLE snapshot %s: %s groups, %s satellites",
        snapshot_dir,
        len(groups),
        total_satellites,
    )
    return snapshot_dir


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Archive complete CelesTrak group responses with provenance hashes"
    )
    parser.add_argument("--groups", nargs="+", default=list(DEFAULT_GROUPS))
    parser.add_argument(
        "--output-root", type=Path, default=Path("tle_archive") / "celestrak"
    )
    parser.add_argument("--timeout-seconds", type=float, default=120.0)
    parser.add_argument(
        "--resume-snapshot",
        type=Path,
        help="Resume an incomplete snapshot after verifying all existing files",
    )
    args = parser.parse_args()
    if args.timeout_seconds <= 0:
        parser.error("--timeout-seconds must be positive")
    if len(set(args.groups)) != len(args.groups):
        parser.error("--groups contains duplicates")
    try:
        snapshot_dir = archive_snapshot(
            list(args.groups),
            args.output_root,
            float(args.timeout_seconds),
            resume_snapshot=args.resume_snapshot,
        )
    except Exception as exc:
        logger.error("TLE snapshot failed: %s", exc)
        return 1
    logger.info("Snapshot directory: %s", snapshot_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
