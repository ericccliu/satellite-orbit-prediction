"""Offline tests for immutable raw-TLE snapshot archiving."""

import hashlib
import json

import archive_tle_snapshots as archive


ONEWEB_TLE = (
    b"ONEWEB-0012\r\n"
    b"1 44057U 19010A   26220.00711682  .00001104  00000+0  28535-2 0  9998\r\n"
    b"2 44057  87.9082 218.4892 0001759 100.1959 259.9370 13.16589912358384\r\n"
)


def test_validate_payload_preserves_catalogue_and_epoch_contract():
    metadata = archive._validate_payload(ONEWEB_TLE)

    assert metadata["satellite_count"] == 1
    assert metadata["norad_ids"] == ["44057"]
    assert metadata["tle_epoch_min_utc"].startswith("2026-08-08T00:10:14")
    assert metadata["tle_epoch_max_utc"] == metadata["tle_epoch_min_utc"]


def test_archive_snapshot_writes_exact_bytes_and_hash_manifest(tmp_path, monkeypatch):
    monkeypatch.setattr(
        archive,
        "_fetch_group",
        lambda group, timeout: (
            f"https://example.test/?GROUP={group}",
            ONEWEB_TLE,
            {"etag": '"fixed"'},
        ),
    )
    monkeypatch.setattr(archive, "_git_revision", lambda: "a" * 40)

    snapshot_dir = archive.archive_snapshot(["oneweb"], tmp_path, 1.0)
    manifest = json.loads((snapshot_dir / "manifest.json").read_text(encoding="utf-8"))

    assert (snapshot_dir / "oneweb.tle").read_bytes() == ONEWEB_TLE
    assert manifest["total_satellites"] == 1
    assert manifest["failed_groups"] == {}
    assert manifest["groups"]["oneweb"]["sha256"] == hashlib.sha256(
        ONEWEB_TLE
    ).hexdigest()
    assert (snapshot_dir / "manifest.sha256").read_text(encoding="ascii").endswith(
        "  manifest.json\n"
    )


def test_resume_verifies_existing_files_and_fetches_only_missing_group(
    tmp_path, monkeypatch
):
    calls = []
    state = {"starlink_failed": False}

    def fetch(group, timeout):
        calls.append(group)
        if group == "starlink" and not state["starlink_failed"]:
            state["starlink_failed"] = True
            raise RuntimeError("limited")
        return f"https://example.test/?GROUP={group}", ONEWEB_TLE, {}

    monkeypatch.setattr(archive, "_fetch_group", fetch)
    monkeypatch.setattr(archive, "_git_revision", lambda: None)
    try:
        archive.archive_snapshot(["oneweb", "starlink"], tmp_path, 1.0)
    except RuntimeError as exc:
        assert "incomplete" in str(exc)
    snapshot_dir = next(tmp_path.iterdir())
    calls.clear()

    archive.archive_snapshot(
        ["oneweb", "starlink"], tmp_path, 1.0, resume_snapshot=snapshot_dir
    )
    manifest = json.loads((snapshot_dir / "manifest.json").read_text(encoding="utf-8"))

    assert calls == ["starlink"]
    assert manifest["successful_group_count"] == 2
    assert manifest["failed_groups"] == {}
