"""Contract and local-binary regression tests for the GMAT CLI adapter."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
import pytest

from config import config
from gmat_propagator import (
    GMATBackend,
    GMATPropagationError,
    GMATSettings,
    _continuous_tt_offsets,
    _format_gmat_utc,
    _parse_schatten_range,
    probe_gmat,
)
from hpop_propagator import HPOPPropagator, PropagationConfig
from label_contracts import residual_label_contract


TLE_LINE_1 = "1 27421U 02021A   02124.48976499 -.00021470  00000-0 -89879-2 0    20"
TLE_LINE_2 = "2 27421  98.7490 199.5121 0001333 133.9522 226.1918 14.26113993    62"


def _local_settings(**changes) -> GMATSettings:
    settings = GMATSettings.from_project_config()
    if not settings.executable.is_file():
        pytest.skip("The optional GMAT executable is not present")
    return replace(settings, **changes)


def test_probe_reports_versioned_environment_data():
    inventory = probe_gmat(_local_settings())

    assert inventory["version"] == "R2026a"
    assert inventory["native_frame"] == "EarthICRF"
    assert inventory["canonical_frame"] == "GCRS"
    assert isinstance(inventory["has_console"], bool)
    assert inventory["has_console"] is True
    assert inventory["has_nrlmsise00"] is True
    assert datetime.fromisoformat(inventory["eop_start"]) < datetime.fromisoformat(
        inventory["eop_end"]
    )
    assert inventory["cssi_observed_end"] is not None
    assert datetime.fromisoformat(inventory["schatten_start"]) < datetime.fromisoformat(
        inventory["schatten_end"]
    )
    assert len(inventory["startup_file_sha256"]) == 64
    assert len(inventory["eop_sha256"]) == 64
    assert len(inventory["gravity_sha256"]) == 64
    assert len(inventory["planetary_ephemeris_sha256"]) == 64
    assert len(inventory["leap_seconds_sha256"]) == 64
    assert len(inventory["nutation_sha256"]) == 64
    assert len(inventory["icrf_sha256"]) == 64


def test_gmat_epoch_format_and_environment_guards():
    assert _format_gmat_utc(
        datetime(2022, 1, 1, 23, 59, 59, 999600, tzinfo=timezone.utc)
    ) == "02 Jan 2022 00:00:00.000"

    backend = GMATBackend(_local_settings())
    with pytest.raises(GMATPropagationError, match="disabled by default"):
        backend.validate_tle_label_generation()
    inventory = probe_gmat(backend.settings)
    first_uncovered_day = datetime.fromisoformat(inventory["eop_end"]).replace(
        tzinfo=timezone.utc
    ) + timedelta(days=1)
    with pytest.raises(GMATPropagationError, match="EOP data do not cover"):
        backend._validate_environment_dates(
            [first_uncovered_day]
        )


def test_continuous_offsets_include_utc_leap_seconds_and_direct_epoch_is_exact():
    before = datetime(2016, 12, 31, 23, 59, 59, tzinfo=timezone.utc)
    after = datetime(2017, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    assert _continuous_tt_offsets(before, [after])[0] == pytest.approx(2.0, abs=1e-5)

    backend = GMATBackend(_local_settings())
    with pytest.raises(GMATPropagationError, match="aligned to one millisecond"):
        backend.propagate(
            np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0]),
            datetime(2022, 1, 1, 0, 0, 0, 123, tzinfo=timezone.utc),
            [datetime(2022, 1, 1, 0, 1, tzinfo=timezone.utc)],
            PropagationConfig(include_drag=False),
        )


def test_schatten_markers_and_drag_weather_coverage(tmp_path):
    cssi = tmp_path / "space-weather.txt"
    cssi.write_text(
        "UPDATED 2022 Jan 31\n"
        "BEGIN OBSERVED\n"
        "2022 1 1  0\n"
        "2022 1 31  0\n"
        "END OBSERVED\n"
        # Deliberately extends farther than Schatten.  GMAT uses Schatten, not
        # these CSSI prediction blocks, for PredictedWeatherSource='SchattenFile'.
        "BEGIN MONTHLY_PREDICTED\n"
        "2030 12 1  0\n"
        "END MONTHLY_PREDICTED\n",
        encoding="ascii",
    )
    schatten = tmp_path / "schatten.txt"
    schatten.write_text(
        "1 1990  ignored outside markers\n"
        "BEGIN_DATA\n"
        "1 2022  1 2 3\n"
        "6 2022  1 2 3\n"
        "END_DATA\n"
        "12 2099  ignored outside markers\n",
        encoding="ascii",
    )
    assert _parse_schatten_range(schatten) == (
        datetime(2022, 1, 1).date(),
        datetime(2022, 6, 30).date(),
    )

    settings = _local_settings(
        space_weather_mode="files",
        cssi_space_weather_file=cssi,
        schatten_file=schatten,
    )
    no_drag = PropagationConfig(include_drag=False)
    drag = PropagationConfig(include_drag=True)
    requested = [datetime(2022, 2, 1, tzinfo=timezone.utc)]
    # File weather is irrelevant when drag is disabled.
    GMATBackend(settings)._validate_environment_dates(requested, no_drag)
    with pytest.raises(GMATPropagationError, match="beyond observed CSSI"):
        GMATBackend(settings)._validate_environment_dates(requested, drag)

    predicted = GMATBackend(replace(settings, allow_predicted_space_weather=True))
    predicted._validate_environment_dates(
        [datetime(2022, 6, 30, tzinfo=timezone.utc)], drag
    )
    with pytest.raises(GMATPropagationError, match="Schatten predictions"):
        predicted._validate_environment_dates(
            [datetime(2022, 7, 1, tzinfo=timezone.utc)], drag
        )


def test_hpop_preflight_passes_force_configuration_to_gmat_coverage_check():
    class RecordingBackend:
        backend_name = "gmat_cli"

        def __init__(self):
            self.received = None

        def validate_tle_label_generation(self):
            return None

        def validate_time_coverage(self, times, prop_config):
            self.received = (times, prop_config)

    backend = RecordingBackend()
    propagator = object.__new__(HPOPPropagator)
    propagator.config = PropagationConfig(include_drag=True)
    propagator._backend = backend
    requested = [datetime(2022, 1, 1, tzinfo=timezone.utc)]

    propagator.validate_tle_label_generation(requested)

    assert backend.received is not None
    received_times, received_config = backend.received
    assert received_times == requested
    assert received_config is propagator.config


def test_report_parser_restores_requested_order_and_rejects_missing_rows(tmp_path):
    report = tmp_path / "states.csv"
    report.write_text(
        "1,11,12,13,14,15,16\n0,1,2,3,4,5,6\n",
        encoding="utf-8",
    )
    states = GMATBackend._parse_report(
        report, expected_rows=2, expected_state_columns=6
    )
    assert states[:, 0].tolist() == [1.0, 11.0]

    with pytest.raises(GMATPropagationError, match="expected exactly 3"):
        GMATBackend._parse_report(
            report, expected_rows=3, expected_state_columns=6
        )


def test_tle_seeded_labels_require_both_explicit_experiment_gates(monkeypatch):
    baseline_pos = np.array([[7000.0, 0.0, 0.0], [6999.0, 10.0, 0.0]])
    baseline_vel = np.array([[0.0, 7.5, 0.0], [-0.01, 7.5, 0.0]])
    timestamps = pd.date_range("2022-01-01T00:00:00Z", periods=2, freq="6min")
    frame = pd.DataFrame(
        {
            "positions": [baseline_pos + np.array([1.0, 0.0, 0.0])],
            "velocities": [baseline_vel.copy()],
            "sgp4_positions": [baseline_pos],
            "sgp4_velocities": [baseline_vel],
            "timestamps": [timestamps.tolist()],
            "label_source": ["gmat_tle_experimental"],
            "propagator_backend": ["gmat_cli"],
            "label_quality": ["experimental_tle_seeded"],
            "state_frame": ["GCRS"],
            "native_state_frame": ["EarthICRF"],
            "native_residual_frame": ["EarthICRF"],
            "baseline_frame": ["GCRS"],
            "frame_transform": [
                "differential_coregistration:"
                "skyfield_gcrs_sgp4_plus_gmat_earthicrf_high_minus_gmat_spicesgp4"
            ],
            "time_scale": ["UTC"],
            "state_units": ["km,km/s"],
            "force_model_fingerprint": ["a" * 64],
            "sgp4_alignment_max_position_km": [0.01],
            "sgp4_alignment_max_velocity_km_s": [1e-5],
            "alignment_check_is_orbit_truth_validation": [False],
        }
    )

    monkeypatch.setattr(config, "GMAT_ALLOW_TLE_SEEDED_EXPERIMENT", False)
    monkeypatch.setattr(config, "ALLOW_EXPERIMENTAL_NUMERICAL_LABELS", True)
    allowed, reason = residual_label_contract(frame)
    assert not allowed
    assert "GMAT_ALLOW_TLE_SEEDED_EXPERIMENT" in reason

    monkeypatch.setattr(config, "GMAT_ALLOW_TLE_SEEDED_EXPERIMENT", True)
    monkeypatch.setattr(config, "ALLOW_EXPERIMENTAL_NUMERICAL_LABELS", False)
    allowed, reason = residual_label_contract(frame)
    assert not allowed
    assert "ALLOW_EXPERIMENTAL_NUMERICAL_LABELS" in reason

    monkeypatch.setattr(config, "ALLOW_EXPERIMENTAL_NUMERICAL_LABELS", True)
    assert residual_label_contract(frame) == (True, "ok")


def test_force_fingerprint_ignores_execution_only_settings():
    settings = _local_settings()
    inventory = probe_gmat(settings)
    propagation = PropagationConfig()
    first = GMATBackend(settings)._runtime_provenance(
        inventory, propagation, initialization="tle_sgp4_switch"
    )
    relocated_inventory = dict(inventory)
    for key in (
        "root",
        "executable",
        "startup_file",
        "eop_file",
        "gravity_file",
        "planetary_ephemeris_file",
        "planetary_spk_file",
        "leap_seconds_file",
        "nutation_file",
        "icrf_file",
        "cssi_file",
        "schatten_file",
    ):
        relocated_inventory[key] = f"C:/different-install/{key}"
    second = GMATBackend(
        replace(
            settings,
            root=Path("C:/different-install/GMAT"),
            executable=Path("C:/different-install/GMAT/bin/GMAT.exe"),
            gravity_file="same-coefficients-under-a-different-name.cof",
            timeout_seconds=settings.timeout_seconds + 10.0,
            keep_temporary_files=not settings.keep_temporary_files,
        )
    )._runtime_provenance(
        relocated_inventory, propagation, initialization="tle_sgp4_switch"
    )
    assert first["force_model_fingerprint"] == second["force_model_fingerprint"]
    assert first["force_model"]["mass_kg"] == propagation.mass_kg
    assert first["force_model"]["area_m2"] == propagation.cross_section_m2
    assert first["force_model"]["include_drag"] is True

    changed_icrf = dict(inventory)
    changed_icrf["icrf_sha256"] = "f" * 64
    third = GMATBackend(settings)._runtime_provenance(
        changed_icrf, propagation, initialization="tle_sgp4_switch"
    )
    assert first["force_model_fingerprint"] != third["force_model_fingerprint"]


def test_local_gmat_tle_mission_matches_skyfield_sgp4_contract(
    tmp_path, monkeypatch
):
    """Exercise the real GMAT executable when the optional bundle is installed."""
    from skyfield.api import EarthSatellite, load

    settings = _local_settings(
        allow_tle_seeded_experiment=True,
        keep_temporary_files=True,
    )
    retained = tmp_path / "retained-gmat-run"

    def retained_directory(*, prefix, dir):
        del prefix, dir
        retained.mkdir()
        return str(retained)

    monkeypatch.setattr("gmat_propagator.tempfile.mkdtemp", retained_directory)
    backend = GMATBackend(settings)
    propagator = object.__new__(HPOPPropagator)
    propagator.config = PropagationConfig(
        include_j2=True,
        include_drag=True,
        include_srp=False,
        include_third_body=False,
    )
    propagator._backend = backend

    timescale = load.timescale()
    epoch = EarthSatellite(
        TLE_LINE_1, TLE_LINE_2, "AQUA", timescale
    ).epoch.utc_datetime()
    times = [
        epoch,
        epoch + timedelta(seconds=60),
        epoch - timedelta(seconds=60),
        epoch + timedelta(seconds=120),
        epoch - timedelta(seconds=120),
        epoch + timedelta(seconds=60),
    ]
    result = propagator.compute_sgp4_hpop_residual(
        TLE_LINE_1, TLE_LINE_2, "AQUA", times
    )

    for key in (
        "sgp4_positions",
        "sgp4_velocities",
        "hpop_positions",
        "hpop_velocities",
    ):
        assert result[key].shape == (len(times), 3)
        assert np.isfinite(result[key]).all()
    assert np.array_equal(result["hpop_positions"][1], result["hpop_positions"][5])
    # The adapter quantizes UTCGregorian to milliseconds and GMAT reports
    # finite-precision Cartesian states; a tiny epoch discrepancy is expected.
    assert np.linalg.norm(result["residual_positions"][0]) < 1e-5
    assert np.max(np.linalg.norm(result["residual_positions"], axis=1)) > 1e-5

    provenance = propagator.get_provenance()
    assert provenance["label_source"] == "gmat_tle_experimental"
    assert provenance["backend_version"] == "R2026a"
    assert provenance["state_frame"] == "GCRS"
    assert provenance["native_state_frame"] == "EarthICRF"
    assert provenance["native_residual_frame"] == "EarthICRF"
    assert provenance["frame_transform"].startswith("differential_coregistration:")
    assert provenance["alignment_check_is_orbit_truth_validation"] is False
    assert provenance["gravity_degree"] == settings.gravity_degree
    assert provenance["atmosphere_model"] == "NRLMSISE00"
    assert provenance["sgp4_alignment_max_position_km"] < 0.1
    assert provenance["sgp4_alignment_max_velocity_km_s"] < 1e-4
    assert len(provenance["force_model_fingerprint"]) == 64

    script_path = retained / "propagation.script"
    tle_path = retained / "input.tle"
    assert script_path.is_file() and tle_path.is_file()
    script_text = script_path.read_text(encoding="utf-8")
    assert tle_path.resolve().as_posix() in script_text
    assert "__GMAT_TLE_PATH__" not in script_text

    rerun_log = retained / "rerun.log"
    command = [str(settings.executable)]
    if settings.executable.name.casefold() == "gmat.exe":
        command.extend(["--no_splash", "--minimize"])
    command.extend(
        ["--run", str(script_path), "--exit", "--logfile", str(rerun_log)]
    )
    rerun = subprocess.run(
        command,
        cwd=str(settings.root / "bin"),
        capture_output=True,
        text=True,
        timeout=settings.timeout_seconds,
        check=False,
    )
    diagnostics = "\n".join(
        [
            rerun.stdout or "",
            rerun.stderr or "",
            rerun_log.read_text(encoding="utf-8", errors="replace"),
        ]
    )
    assert rerun.returncode == 0
    assert "Successfully interpreted the script" in diagnostics
    assert "Mission run completed." in diagnostics


def test_local_r2026a_nrlmsise00_predicted_weather_short_arc():
    """Run a three-minute current-era direct-state smoke case with public MSISE-00."""

    settings = _local_settings(
        atmosphere_model="NRLMSISE00",
        space_weather_mode="files",
        allow_predicted_space_weather=True,
    )
    inventory = probe_gmat(settings)
    if inventory["version"] != "R2026a" or not inventory["has_nrlmsise00"]:
        pytest.skip("This smoke case requires the public GMAT R2026a MSISE-00 plugin")

    epoch = datetime(2026, 8, 8, 0, 0, 0, tzinfo=timezone.utc)
    times = [epoch + timedelta(seconds=offset) for offset in (0, 60, 180)]
    initial_state = np.array([7000.0, 0.0, 0.0, 0.0, 7.45, 1.0])
    propagation = PropagationConfig(
        include_j2=True,
        include_drag=True,
        include_srp=False,
        include_third_body=True,
    )

    backend = GMATBackend(settings)
    positions, velocities = backend.propagate(
        initial_state, epoch, times, propagation
    )

    assert positions.shape == velocities.shape == (3, 3)
    assert np.isfinite(positions).all() and np.isfinite(velocities).all()
    assert np.all(np.linalg.norm(np.diff(positions, axis=0), axis=1) > 100.0)
    provenance = backend.last_provenance
    assert provenance["backend"] == "gmat_cli"
    assert provenance["backend_version"] == "R2026a"
    assert provenance["atmosphere_model"] == "NRLMSISE00"
    assert provenance["space_weather_mode"] == "files"
