"""Version-aware GMAT command-line propagation adapter.

The adapter treats GMAT as a numerical propagation engine, not as a source of
orbit truth.  A TLE is a set of SGP4-compatible mean elements; switching from
SGP4 to a numerical force model is therefore exposed only as an explicit
experiment.  Precise labels still require a precise osculating state or an
independently determined ephemeris.

Raw GMAT states use its Earth-centred IAU-2000A/2006 realization named
``EarthICRF``.  TLE experiments form ``GMAT high - GMAT SPICESGP4`` in that
native chain and anchor only the differential correction to Skyfield's GCRS
baseline.  Cartesian units are km and km/s, epochs use UTCGregorian, and no
bare GMAT Modified Julian Dates cross this boundary.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from functools import lru_cache
import calendar
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Any, Iterable, Sequence

import numpy as np

from config import config, logger


GMAT_ADAPTER_VERSION = "2"
GMAT_TLE_LABEL_SOURCE = "gmat_tle_experimental"
GMAT_CANONICAL_FRAME = "GCRS"
GMAT_NATIVE_FRAME = "EarthICRF"


class GMATPropagationError(RuntimeError):
    """Raised when GMAT cannot produce a complete, validated state sequence."""


@dataclass(frozen=True)
class GMATSettings:
    """Validated configuration used to generate one reproducible GMAT script."""

    root: Path
    executable: Path
    timeout_seconds: float = 120.0
    gravity_degree: int = 70
    gravity_order: int = 70
    gravity_file: str = "EGM96.cof"
    atmosphere_model: str = "JacchiaRoberts"
    space_weather_mode: str = "constant"
    cssi_space_weather_file: Path | None = None
    schatten_file: Path | None = None
    f107: float = 150.0
    f107a: float = 150.0
    magnetic_index: float = 3.0
    integrator: str = "RungeKutta89"
    initial_step_seconds: float = 10.0
    minimum_step_seconds: float = 0.001
    maximum_step_seconds: float = 60.0
    accuracy: float = 1e-11
    max_step_attempts: int = 50
    relativistic_correction: bool = True
    require_eop_coverage: bool = True
    allow_predicted_space_weather: bool = False
    allow_tle_seeded_experiment: bool = False
    sgp4_position_tolerance_km: float = 0.1
    sgp4_velocity_tolerance_km_s: float = 1e-4
    keep_temporary_files: bool = False

    @classmethod
    def from_project_config(cls) -> "GMATSettings":
        project_root = Path(__file__).resolve().parent
        root_value = Path(str(getattr(config, "GMAT_ROOT", "gmat-win-R2026a")))
        root = root_value if root_value.is_absolute() else project_root / root_value
        root = root.resolve()

        executable_value = getattr(config, "GMAT_EXECUTABLE", None)
        if executable_value:
            executable = Path(str(executable_value))
            if not executable.is_absolute():
                executable = project_root / executable
        else:
            console = root / "bin" / "GmatConsole.exe"
            executable = console if console.is_file() else root / "bin" / "GMAT.exe"

        def optional_path(name: str, default: Path) -> Path:
            value = getattr(config, name, None)
            path = Path(str(value)) if value else default
            if not path.is_absolute():
                path = project_root / path
            return path.resolve()

        return cls(
            root=root,
            executable=executable.resolve(),
            timeout_seconds=float(getattr(config, "GMAT_TIMEOUT_SECONDS", 120.0)),
            gravity_degree=int(getattr(config, "GMAT_GRAVITY_DEGREE", 70)),
            gravity_order=int(getattr(config, "GMAT_GRAVITY_ORDER", 70)),
            gravity_file=str(getattr(config, "GMAT_GRAVITY_FILE", "EGM96.cof")),
            atmosphere_model=str(
                getattr(config, "GMAT_ATMOSPHERE_MODEL", "NRLMSISE00")
            ),
            space_weather_mode=str(
                getattr(config, "GMAT_SPACE_WEATHER_MODE", "constant")
            ).lower(),
            cssi_space_weather_file=optional_path(
                "GMAT_CSSI_SPACE_WEATHER_FILE",
                root / "data" / "atmosphere" / "earth" / "SpaceWeather-All-v1.2.txt",
            ),
            schatten_file=optional_path(
                "GMAT_SCHATTEN_FILE",
                root / "data" / "atmosphere" / "earth" / "SchattenPredict.txt",
            ),
            f107=float(getattr(config, "GMAT_F107", 150.0)),
            f107a=float(getattr(config, "GMAT_F107A", 150.0)),
            magnetic_index=float(getattr(config, "GMAT_MAGNETIC_INDEX", 3.0)),
            integrator=str(getattr(config, "GMAT_INTEGRATOR", "RungeKutta89")),
            initial_step_seconds=float(getattr(config, "GMAT_INITIAL_STEP_SECONDS", 10.0)),
            minimum_step_seconds=float(getattr(config, "GMAT_MINIMUM_STEP_SECONDS", 0.001)),
            maximum_step_seconds=float(getattr(config, "GMAT_MAXIMUM_STEP_SECONDS", 60.0)),
            accuracy=float(getattr(config, "GMAT_ACCURACY", 1e-11)),
            max_step_attempts=int(getattr(config, "GMAT_MAX_STEP_ATTEMPTS", 50)),
            relativistic_correction=bool(
                getattr(config, "GMAT_RELATIVISTIC_CORRECTION", True)
            ),
            require_eop_coverage=bool(getattr(config, "GMAT_REQUIRE_EOP_COVERAGE", True)),
            allow_predicted_space_weather=bool(
                getattr(config, "GMAT_ALLOW_PREDICTED_SPACE_WEATHER", False)
            ),
            allow_tle_seeded_experiment=bool(
                getattr(config, "GMAT_ALLOW_TLE_SEEDED_EXPERIMENT", False)
            ),
            sgp4_position_tolerance_km=float(
                getattr(config, "GMAT_SGP4_POSITION_TOLERANCE_KM", 0.1)
            ),
            sgp4_velocity_tolerance_km_s=float(
                getattr(config, "GMAT_SGP4_VELOCITY_TOLERANCE_KM_S", 1e-4)
            ),
            keep_temporary_files=bool(getattr(config, "GMAT_KEEP_TEMPORARY_FILES", False)),
        )


def _as_utc(value: datetime, *, name: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{name} must be a datetime, got {type(value).__name__}")
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _normalize_times(time_points: Sequence[datetime]) -> list[datetime]:
    return [_as_utc(value, name="time point") for value in time_points]


_MONTHS = (
    "Jan",
    "Feb",
    "Mar",
    "Apr",
    "May",
    "Jun",
    "Jul",
    "Aug",
    "Sep",
    "Oct",
    "Nov",
    "Dec",
)


def _format_gmat_utc(value: datetime) -> str:
    value = _quantize_gmat_epoch(value)
    return (
        f"{value.day:02d} {_MONTHS[value.month - 1]} {value.year:04d} "
        f"{value.hour:02d}:{value.minute:02d}:{value.second:02d}.{value.microsecond // 1000:03d}"
    )


def _quantize_gmat_epoch(value: datetime) -> datetime:
    value = _as_utc(value, name="epoch")
    # The supported GMAT CLI contract uses millisecond UTCGregorian epochs. Round
    # explicitly (including a possible day carry) so state and epoch stay aligned.
    value = value + timedelta(microseconds=500)
    return value.replace(microsecond=(value.microsecond // 1000) * 1000)


def _continuous_tt_offsets(
    epoch: datetime, time_points: Sequence[datetime]
) -> list[float]:
    """Return physical elapsed seconds, including UTC leap seconds."""
    from skyfield.api import load

    timescale = load.timescale()
    epoch_time = timescale.from_datetime(_as_utc(epoch, name="epoch"))
    offsets: list[float] = []
    for value in time_points:
        target = timescale.from_datetime(_as_utc(value, name="time point"))
        # Do not subtract the combined ~2.4-million-day Julian dates: doing so
        # loses tens of microseconds to floating-point cancellation.  Skyfield
        # deliberately stores the integer and fractional components separately.
        day_delta = (target.whole - epoch_time.whole) + (
            target.tt_fraction - epoch_time.tt_fraction
        )
        offsets.append(float(day_delta * 86400.0))
    return offsets


def _gmat_path(path: Path) -> str:
    value = path.resolve().as_posix()
    if "'" in value or "\n" in value or "\r" in value:
        raise ValueError(f"GMAT path cannot contain quotes or newlines: {path}")
    return value


@lru_cache(maxsize=32)
def _sha256_file_cached(path_text: str, size: int, mtime_ns: int) -> str:
    del size, mtime_ns  # They are cache-key components that invalidate changed files.
    digest = hashlib.sha256()
    with Path(path_text).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_file(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    stat = path.stat()
    return _sha256_file_cached(str(path.resolve()), stat.st_size, stat.st_mtime_ns)


def _parse_eop_range(path: Path) -> tuple[date, date] | None:
    dates: list[date] = []
    if not path.is_file():
        return None
    pattern = re.compile(r"^\s*(\d{4})\s+(\d{1,2})\s+(\d{1,2})\s+\d+")
    with path.open("r", encoding="ascii", errors="ignore") as stream:
        for line in stream:
            match = pattern.match(line)
            if match:
                try:
                    dates.append(date(*(int(part) for part in match.groups())))
                except ValueError:
                    continue
    if not dates:
        return None
    return min(dates), max(dates)


def _parse_cssi_dates(path: Path) -> dict[str, date | None]:
    result: dict[str, date | None] = {
        "updated": None,
        "observed_start": None,
        "observed_end": None,
        "daily_predicted_end": None,
        "monthly_predicted_end": None,
    }
    if not path.is_file():
        return result
    section = ""
    pattern = re.compile(r"^\s*(\d{4})\s+(\d{1,2})\s+(\d{1,2})\s+")
    with path.open("r", encoding="ascii", errors="ignore") as stream:
        for line in stream:
            stripped = line.strip()
            if stripped.startswith("UPDATED "):
                match = re.search(r"UPDATED\s+(\d{4})\s+([A-Za-z]{3})\s+(\d{1,2})", stripped)
                if match:
                    month = _MONTHS.index(match.group(2).title()) + 1
                    result["updated"] = date(int(match.group(1)), month, int(match.group(3)))
            elif stripped == "BEGIN OBSERVED":
                section = "observed_end"
            elif stripped == "BEGIN DAILY_PREDICTED":
                section = "daily_predicted_end"
            elif stripped in {"BEGIN MONTHLY_PREDICTED", "BEGIN MONTHLY_FIT"}:
                section = "monthly_predicted_end"
            elif stripped.startswith("END "):
                section = ""
            elif section:
                match = pattern.match(line)
                if match:
                    try:
                        current = date(*(int(part) for part in match.groups()))
                    except ValueError:
                        continue
                    if section == "observed_end":
                        observed_start = result["observed_start"]
                        if observed_start is None or current < observed_start:
                            result["observed_start"] = current
                    previous = result[section]
                    if previous is None or current > previous:
                        result[section] = current
    return result


def _parse_schatten_range(path: Path) -> tuple[date, date] | None:
    """Parse the monthly prediction range inside Schatten data markers."""

    if not path.is_file():
        return None
    months: list[tuple[int, int]] = []
    in_data = False
    pattern = re.compile(r"^\s*(\d{1,2})\s+(\d{4})(?:\s+|$)")
    with path.open("r", encoding="ascii", errors="ignore") as stream:
        for line in stream:
            stripped = line.strip()
            if stripped == "BEGIN_DATA":
                in_data = True
                continue
            if stripped == "END_DATA":
                break
            if not in_data:
                continue
            match = pattern.match(line)
            if not match:
                continue
            month, year = (int(value) for value in match.groups())
            if 1 <= month <= 12:
                months.append((year, month))
    if not months:
        return None
    first_year, first_month = min(months)
    last_year, last_month = max(months)
    return (
        date(first_year, first_month, 1),
        date(last_year, last_month, calendar.monthrange(last_year, last_month)[1]),
    )


_STARTUP_ASSIGNMENT = re.compile(r"^\s*([A-Za-z][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$")


def _startup_file(settings: GMATSettings) -> Path:
    return settings.root / "bin" / "gmat_startup_file.txt"


def _parse_startup_assignments(path: Path) -> dict[str, str]:
    """Return effective (last-definition-wins) GMAT startup assignments."""

    assignments: dict[str, str] = {}
    with path.open("r", encoding="utf-8", errors="replace") as stream:
        for line in stream:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            match = _STARTUP_ASSIGNMENT.match(line)
            if match:
                assignments[match.group(1)] = match.group(2).strip().strip("'\"")
    return assignments


def _resolve_startup_path(
    key: str,
    assignments: dict[str, str],
    startup_dir: Path,
    resolving: tuple[str, ...] = (),
) -> Path | None:
    """Resolve a startup path variable without depending on installation layout."""

    if key not in assignments:
        return None
    if key in resolving:
        chain = " -> ".join((*resolving, key))
        raise GMATPropagationError(f"Cyclic GMAT startup path definition: {chain}")
    raw = assignments[key].strip()
    referenced = re.match(r"^([A-Za-z][A-Za-z0-9_]*)(?:[\\/](.*))?$", raw)
    if referenced and referenced.group(1) in assignments:
        base = _resolve_startup_path(
            referenced.group(1), assignments, startup_dir, (*resolving, key)
        )
        if base is None:
            return None
        suffix = referenced.group(2)
        return (base / suffix).resolve() if suffix else base.resolve()
    value = Path(raw)
    return value.resolve() if value.is_absolute() else (startup_dir / value).resolve()


def _startup_data_paths(settings: GMATSettings) -> dict[str, Path | None]:
    startup = _startup_file(settings)
    assignments = _parse_startup_assignments(startup)
    keys = (
        "EOP_FILE",
        "DE405_FILE",
        "PLANETARY_SPK_FILE",
        "LEAP_SECS_FILE",
        "NUTATION_COEFF_FILE",
        "ICRF_FILE",
        "EGM96_FILE",
    )
    return {
        key: _resolve_startup_path(key, assignments, startup.parent) for key in keys
    }


def _has_nrlmsise00(settings: GMATSettings) -> bool:
    """Return whether the selected installation enables the public MSISE-00 plugin."""

    startup = _startup_file(settings)
    if not startup.is_file():
        return False
    startup_text = startup.read_text(encoding="utf-8", errors="ignore")
    enabled = bool(
        re.search(r"^\s*PLUGIN\s*=\s*.*libMsise00", startup_text, re.MULTILINE | re.IGNORECASE)
    )
    binaries = list((settings.root / "plugins").glob("libMsise00*"))
    return enabled and any(path.is_file() for path in binaries)


def _validate_settings(settings: GMATSettings) -> None:
    if not settings.executable.is_file():
        raise GMATPropagationError(f"GMAT executable not found: {settings.executable}")
    if not _startup_file(settings).is_file():
        raise GMATPropagationError(f"GMAT startup file not found under {settings.root}")
    if settings.timeout_seconds <= 0:
        raise ValueError("GMAT timeout_seconds must be positive")
    if settings.gravity_degree < 0 or settings.gravity_order < 0:
        raise ValueError("GMAT gravity degree/order must be non-negative")
    if settings.gravity_order > settings.gravity_degree:
        raise ValueError("GMAT gravity order cannot exceed degree")
    if settings.atmosphere_model not in {
        "JacchiaRoberts",
        "MSISE90",
        "NRLMSISE00",
        "None",
    }:
        raise ValueError(
            "GMAT atmosphere model must be JacchiaRoberts, MSISE90, "
            "NRLMSISE00, or None"
        )
    if settings.atmosphere_model == "NRLMSISE00" and not _has_nrlmsise00(settings):
        raise GMATPropagationError(
            "NRLMSISE00 was requested, but libMsise00 is missing or disabled in "
            f"{_startup_file(settings)}"
        )
    if settings.space_weather_mode not in {"constant", "files"}:
        raise ValueError("GMAT_SPACE_WEATHER_MODE must be 'constant' or 'files'")
    if settings.integrator not in {"RungeKutta89", "PrinceDormand78"}:
        raise ValueError("GMAT integrator must be RungeKutta89 or PrinceDormand78")
    if not 0 < settings.accuracy < 1:
        raise ValueError("GMAT accuracy must be between zero and one")
    if settings.minimum_step_seconds < 0 or settings.maximum_step_seconds <= 0:
        raise ValueError("GMAT integration step bounds are invalid")
    if settings.minimum_step_seconds > settings.maximum_step_seconds:
        raise ValueError("GMAT minimum step cannot exceed maximum step")


def _gravity_path(settings: GMATSettings) -> Path:
    value = Path(settings.gravity_file)
    if value.is_absolute():
        return value.resolve()
    startup_egm96 = _startup_data_paths(settings).get("EGM96_FILE")
    if (
        startup_egm96 is not None
        and value.name.casefold() == startup_egm96.name.casefold()
    ):
        return startup_egm96
    return (settings.root / "data" / "gravity" / "earth" / value).resolve()


def probe_gmat(settings: GMATSettings | None = None) -> dict[str, Any]:
    """Return a read-only inventory of the selected GMAT installation."""

    settings = settings or GMATSettings.from_project_config()
    _validate_settings(settings)
    startup_file = _startup_file(settings)
    startup_paths = _startup_data_paths(settings)
    eop_file = startup_paths["EOP_FILE"]
    gravity_file = _gravity_path(settings)
    planetary_ephemeris = startup_paths["DE405_FILE"]
    planetary_spk = startup_paths["PLANETARY_SPK_FILE"]
    leap_seconds_file = startup_paths["LEAP_SECS_FILE"]
    nutation_file = startup_paths["NUTATION_COEFF_FILE"]
    icrf_file = startup_paths["ICRF_FILE"]
    eop_range = _parse_eop_range(eop_file) if eop_file is not None else None
    cssi = _parse_cssi_dates(settings.cssi_space_weather_file)
    schatten_range = _parse_schatten_range(settings.schatten_file)
    readme = settings.root / "README.txt"
    version = "unknown"
    if readme.is_file():
        match = re.search(r"(?:GMAT\s+)?Version\s+(R\d{4}[a-z])", readme.read_text(errors="ignore"))
        if match:
            version = match.group(1)
    if version == "unknown":
        match = re.search(r"R\d{4}[a-z]", settings.root.name)
        if match:
            version = match.group(0)
    return {
        "available": True,
        "version": version,
        "root": str(settings.root),
        "executable": str(settings.executable),
        "has_console": (settings.root / "bin" / "GmatConsole.exe").is_file(),
        "has_nrlmsise00": _has_nrlmsise00(settings),
        "native_frame": GMAT_NATIVE_FRAME,
        "canonical_frame": GMAT_CANONICAL_FRAME,
        "startup_file": str(startup_file),
        "startup_file_sha256": _sha256_file(startup_file),
        "eop_file": str(eop_file) if eop_file is not None else None,
        "eop_start": eop_range[0].isoformat() if eop_range else None,
        "eop_end": eop_range[1].isoformat() if eop_range else None,
        "eop_sha256": _sha256_file(eop_file),
        "gravity_file": str(gravity_file),
        "gravity_sha256": _sha256_file(gravity_file),
        "planetary_ephemeris_file": (
            str(planetary_ephemeris) if planetary_ephemeris is not None else None
        ),
        "planetary_ephemeris_sha256": _sha256_file(planetary_ephemeris),
        "planetary_spk_file": str(planetary_spk) if planetary_spk is not None else None,
        "planetary_spk_sha256": _sha256_file(planetary_spk),
        "leap_seconds_file": (
            str(leap_seconds_file) if leap_seconds_file is not None else None
        ),
        "leap_seconds_sha256": _sha256_file(leap_seconds_file),
        "nutation_file": str(nutation_file) if nutation_file is not None else None,
        "nutation_sha256": _sha256_file(nutation_file),
        "icrf_file": str(icrf_file) if icrf_file is not None else None,
        "icrf_sha256": _sha256_file(icrf_file),
        "cssi_file": str(settings.cssi_space_weather_file),
        "cssi_sha256": _sha256_file(settings.cssi_space_weather_file),
        "schatten_file": str(settings.schatten_file),
        "schatten_sha256": _sha256_file(settings.schatten_file),
        "cssi_updated": cssi["updated"].isoformat() if cssi["updated"] else None,
        "cssi_observed_start": (
            cssi["observed_start"].isoformat() if cssi["observed_start"] else None
        ),
        "cssi_observed_end": (
            cssi["observed_end"].isoformat() if cssi["observed_end"] else None
        ),
        "cssi_daily_predicted_end": (
            cssi["daily_predicted_end"].isoformat()
            if cssi["daily_predicted_end"]
            else None
        ),
        "cssi_monthly_predicted_end": (
            cssi["monthly_predicted_end"].isoformat()
            if cssi["monthly_predicted_end"]
            else None
        ),
        "schatten_start": (
            schatten_range[0].isoformat() if schatten_range else None
        ),
        "schatten_end": (
            schatten_range[1].isoformat() if schatten_range else None
        ),
    }


class GMATBackend:
    """Duck-typed HPOP backend implemented through GMAT script execution."""

    backend_name = "gmat_cli"

    def __init__(self, settings: GMATSettings | None = None):
        self.settings = settings or GMATSettings.from_project_config()
        self._last_provenance: dict[str, Any] | None = None

    def is_available(self) -> bool:
        try:
            _validate_settings(self.settings)
        except (ValueError, GMATPropagationError):
            return False
        return True

    def validate_tle_label_generation(self) -> None:
        if not self.settings.allow_tle_seeded_experiment:
            raise GMATPropagationError(
                "GMAT TLE-seeded numerical propagation is disabled by default because a TLE "
                "contains SGP4-compatible mean elements, not a precise osculating state. Set "
                "GMAT_ALLOW_TLE_SEEDED_EXPERIMENT=True only for propagation-sensitivity or "
                "surrogate-model experiments; do not treat the output as precision truth."
            )

    def validate_time_coverage(
        self, time_points: Sequence[datetime], prop_config: Any | None = None
    ) -> dict[str, Any]:
        """Fail before worker launch when environmental data cannot cover the grid."""
        return self._validate_environment_dates(
            _normalize_times(time_points), prop_config=prop_config
        )

    def _validate_environment_dates(
        self, times: Iterable[datetime], prop_config: Any | None = None
    ) -> dict[str, Any]:
        times = list(times)
        if not times:
            return probe_gmat(self.settings)
        inventory = probe_gmat(self.settings)
        minimum = min(times).date()
        maximum = max(times).date()
        if self.settings.require_eop_coverage:
            eop_start = inventory.get("eop_start")
            eop_end = inventory.get("eop_end")
            if not eop_start or not eop_end:
                raise GMATPropagationError("Unable to determine GMAT EOP data coverage")
            start_date = date.fromisoformat(str(eop_start))
            end_date = date.fromisoformat(str(eop_end))
            if minimum < start_date or maximum > end_date:
                raise GMATPropagationError(
                    "GMAT EOP data do not cover the requested UTC interval: "
                    f"request={minimum.isoformat()}..{maximum.isoformat()}, "
                    f"coverage={start_date.isoformat()}..{end_date.isoformat()}. "
                    "Update the GMAT EOP file or explicitly disable the coverage guard for a "
                    "non-precision experiment."
                )
        check_weather = (
            prop_config is not None
            and bool(getattr(prop_config, "include_drag", False))
            and self.settings.atmosphere_model != "None"
            and self.settings.space_weather_mode == "files"
        )
        if check_weather:
            observed_start_text = inventory.get("cssi_observed_start")
            observed_end_text = inventory.get("cssi_observed_end")
            if not observed_start_text or not observed_end_text:
                raise GMATPropagationError("Unable to determine CSSI observed-data coverage")
            observed_start = date.fromisoformat(str(observed_start_text))
            observed_end = date.fromisoformat(str(observed_end_text))
            if minimum < observed_start:
                raise GMATPropagationError(
                    "Requested GMAT drag interval predates observed CSSI space weather: "
                    f"request_start={minimum.isoformat()}, "
                    f"observed_start={observed_start.isoformat()}."
                )
            if maximum > observed_end and not self.settings.allow_predicted_space_weather:
                raise GMATPropagationError(
                    "Requested GMAT drag interval extends beyond observed CSSI space weather: "
                    f"request_end={maximum.isoformat()}, observed_end={observed_end.isoformat()}. "
                    "Provide updated observed data or explicitly allow predicted weather for an "
                    "experiment."
                )
            if maximum > observed_end:
                schatten_start_text = inventory.get("schatten_start")
                schatten_end_text = inventory.get("schatten_end")
                if not schatten_start_text or not schatten_end_text:
                    raise GMATPropagationError(
                        "Unable to determine Schatten predicted-data coverage"
                    )
                schatten_start = date.fromisoformat(str(schatten_start_text))
                schatten_end = date.fromisoformat(str(schatten_end_text))
                predicted_start = max(minimum, observed_end + timedelta(days=1))
                if predicted_start < schatten_start or maximum > schatten_end:
                    raise GMATPropagationError(
                        "GMAT CSSI observed data plus Schatten predictions do not cover the "
                        "requested drag interval: "
                        f"request={minimum.isoformat()}..{maximum.isoformat()}, "
                        f"observed={observed_start.isoformat()}..{observed_end.isoformat()}, "
                        f"schatten={schatten_start.isoformat()}..{schatten_end.isoformat()}."
                    )
        return inventory

    @staticmethod
    def _spacecraft_block(
        name: str,
        epoch: datetime,
        state: np.ndarray,
        prop_config: Any,
        *,
        tle_path: Path | None = None,
        catalog_id: str | None = None,
    ) -> list[str]:
        values = np.asarray(state, dtype=float)
        if values.shape != (6,) or not np.isfinite(values).all():
            raise ValueError("GMAT initial state must be a finite shape-(6,) vector")
        lines = [
            f"Create Spacecraft {name};",
            f"GMAT {name}.DateFormat = UTCGregorian;",
            f"GMAT {name}.Epoch = '{_format_gmat_utc(epoch)}';",
            f"GMAT {name}.CoordinateSystem = {GMAT_NATIVE_FRAME};",
            f"GMAT {name}.DisplayStateType = Cartesian;",
            f"GMAT {name}.X = {values[0]:.17g};",
            f"GMAT {name}.Y = {values[1]:.17g};",
            f"GMAT {name}.Z = {values[2]:.17g};",
            f"GMAT {name}.VX = {values[3]:.17g};",
            f"GMAT {name}.VY = {values[4]:.17g};",
            f"GMAT {name}.VZ = {values[5]:.17g};",
            f"GMAT {name}.DryMass = {float(prop_config.mass_kg):.17g};",
            f"GMAT {name}.Cd = {float(prop_config.cd):.17g};",
            f"GMAT {name}.Cr = {float(prop_config.cr):.17g};",
            f"GMAT {name}.DragArea = {float(prop_config.cross_section_m2):.17g};",
            f"GMAT {name}.SRPArea = {float(prop_config.cross_section_m2):.17g};",
        ]
        if tle_path is not None:
            tle_value = (
                "__GMAT_TLE_PATH__"
                if tle_path.as_posix() == "__GMAT_TLE_PATH__"
                else _gmat_path(tle_path)
            )
            lines.append(f"GMAT {name}.EphemerisName = '{tle_value}';")
        if catalog_id is not None:
            lines.append(f"GMAT {name}.Id = '{catalog_id}';")
        return lines

    def _force_model_block(self, prop_config: Any) -> list[str]:
        settings = self.settings
        degree = settings.gravity_degree if bool(prop_config.include_j2) else 0
        order = min(settings.gravity_order, degree)
        gravity_path = _gravity_path(settings)
        if not gravity_path.is_file():
            raise GMATPropagationError(f"GMAT gravity file not found: {gravity_path}")
        point_masses = "{Luna, Sun}" if bool(prop_config.include_third_body) else "{}"
        lines = [
            "Create ForceModel GmatForces;",
            "GMAT GmatForces.CentralBody = Earth;",
            "GMAT GmatForces.PrimaryBodies = {Earth};",
            f"GMAT GmatForces.PointMasses = {point_masses};",
            f"GMAT GmatForces.SRP = {'On' if prop_config.include_srp else 'Off'};",
            "GMAT GmatForces.RelativisticCorrection = "
            f"{'On' if settings.relativistic_correction else 'Off'};",
            "GMAT GmatForces.ErrorControl = RSSStep;",
            f"GMAT GmatForces.GravityField.Earth.Degree = {degree};",
            f"GMAT GmatForces.GravityField.Earth.Order = {order};",
            "GMAT GmatForces.GravityField.Earth.PotentialFile = "
            f"'{_gmat_path(gravity_path)}';",
            "GMAT GmatForces.GravityField.Earth.TideModel = 'None';",
        ]
        if bool(prop_config.include_drag) and settings.atmosphere_model != "None":
            lines.extend(
                [
                    "GMAT GmatForces.Drag.AtmosphereModel = "
                    f"'{settings.atmosphere_model}';",
                    f"GMAT GmatForces.Drag.F107 = {settings.f107:.17g};",
                    f"GMAT GmatForces.Drag.F107A = {settings.f107a:.17g};",
                    "GMAT GmatForces.Drag.MagneticIndex = "
                    f"{settings.magnetic_index:.17g};",
                ]
            )
            if settings.space_weather_mode == "files":
                if not settings.cssi_space_weather_file.is_file():
                    raise GMATPropagationError(
                        f"CSSI space-weather file not found: {settings.cssi_space_weather_file}"
                    )
                if not settings.schatten_file.is_file():
                    raise GMATPropagationError(
                        f"Schatten prediction file not found: {settings.schatten_file}"
                    )
                lines.extend(
                    [
                        "GMAT GmatForces.Drag.HistoricWeatherSource = "
                        "'CSSISpaceWeatherFile';",
                        "GMAT GmatForces.Drag.PredictedWeatherSource = 'SchattenFile';",
                        "GMAT GmatForces.Drag.CSSISpaceWeatherFile = "
                        f"'{_gmat_path(settings.cssi_space_weather_file)}';",
                        "GMAT GmatForces.Drag.SchattenFile = "
                        f"'{_gmat_path(settings.schatten_file)}';",
                        "GMAT GmatForces.Drag.SchattenErrorModel = 'Nominal';",
                        "GMAT GmatForces.Drag.SchattenTimingModel = 'NominalCycle';",
                    ]
                )
            else:
                lines.extend(
                    [
                        "GMAT GmatForces.Drag.HistoricWeatherSource = "
                        "'ConstantFluxAndGeoMag';",
                        "GMAT GmatForces.Drag.PredictedWeatherSource = "
                        "'ConstantFluxAndGeoMag';",
                    ]
                )
        else:
            lines.append("GMAT GmatForces.Drag = None;")
        if bool(prop_config.include_srp):
            lines.extend(
                [
                    "GMAT GmatForces.SRP.Flux = 1367;",
                    "GMAT GmatForces.SRP.SRPModel = Spherical;",
                    "GMAT GmatForces.SRP.Nominal_Sun = 149597870.691;",
                ]
            )
        lines.extend(
            [
                "Create Propagator NumericalProp;",
                "GMAT NumericalProp.FM = GmatForces;",
                f"GMAT NumericalProp.Type = {settings.integrator};",
                "GMAT NumericalProp.InitialStepSize = "
                f"{settings.initial_step_seconds:.17g};",
                f"GMAT NumericalProp.Accuracy = {settings.accuracy:.17g};",
                f"GMAT NumericalProp.MinStep = {settings.minimum_step_seconds:.17g};",
                f"GMAT NumericalProp.MaxStep = {settings.maximum_step_seconds:.17g};",
                f"GMAT NumericalProp.MaxStepAttempts = {settings.max_step_attempts};",
                "GMAT NumericalProp.StopIfAccuracyIsViolated = true;",
            ]
        )
        return lines

    @staticmethod
    def _report_block(report_path: Path) -> list[str]:
        report_value = (
            "__GMAT_REPORT_PATH__"
            if report_path.as_posix() == "__GMAT_REPORT_PATH__"
            else _gmat_path(report_path)
        )
        return [
            "Create ReportFile ResultReport;",
            f"GMAT ResultReport.Filename = '{report_value}';",
            "GMAT ResultReport.Precision = 17;",
            "GMAT ResultReport.WriteHeaders = false;",
            "GMAT ResultReport.FixedWidth = Off;",
            "GMAT ResultReport.Delimiter = ',';",
            "GMAT ResultReport.WriteReport = true;",
            "Create Variable SampleIndex;",
        ]

    @staticmethod
    def _report_command(index: int, high_name: str, baseline_name: str | None) -> list[str]:
        fields = [
            f"{high_name}.{GMAT_NATIVE_FRAME}.X",
            f"{high_name}.{GMAT_NATIVE_FRAME}.Y",
            f"{high_name}.{GMAT_NATIVE_FRAME}.Z",
            f"{high_name}.{GMAT_NATIVE_FRAME}.VX",
            f"{high_name}.{GMAT_NATIVE_FRAME}.VY",
            f"{high_name}.{GMAT_NATIVE_FRAME}.VZ",
        ]
        if baseline_name is not None:
            fields.extend(
                [
                    f"{baseline_name}.{GMAT_NATIVE_FRAME}.X",
                    f"{baseline_name}.{GMAT_NATIVE_FRAME}.Y",
                    f"{baseline_name}.{GMAT_NATIVE_FRAME}.Z",
                    f"{baseline_name}.{GMAT_NATIVE_FRAME}.VX",
                    f"{baseline_name}.{GMAT_NATIVE_FRAME}.VY",
                    f"{baseline_name}.{GMAT_NATIVE_FRAME}.VZ",
                ]
            )
        return [
            f"GMAT SampleIndex = {index};",
            "Report ResultReport SampleIndex " + " ".join(fields) + ";",
        ]

    @staticmethod
    def _group_offsets(offsets: Sequence[float]) -> tuple[list[tuple[float, list[int]]], ...]:
        grouped: dict[float, list[int]] = {}
        for index, value in enumerate(offsets):
            # At picosecond precision, times that are indistinguishable to GMAT
            # should share one propagation state while retaining duplicate rows.
            key = round(float(value), 12)
            grouped.setdefault(key, []).append(index)
        zero = [(value, indices) for value, indices in grouped.items() if value == 0.0]
        positive = sorted(
            ((value, indices) for value, indices in grouped.items() if value > 0.0),
            key=lambda item: item[0],
        )
        negative = sorted(
            ((value, indices) for value, indices in grouped.items() if value < 0.0),
            key=lambda item: item[0],
            reverse=True,
        )
        return zero, positive, negative

    def _build_state_script(
        self,
        initial_state: np.ndarray,
        epoch: datetime,
        offsets: Sequence[float],
        prop_config: Any,
        report_path: Path,
    ) -> str:
        zero, positive, negative = self._group_offsets(offsets)
        lines = ["% Generated by gmat_propagator.py; do not edit."]
        for name in ("HighForward", "HighBackward"):
            lines.extend(self._spacecraft_block(name, epoch, initial_state, prop_config))
        lines.extend(self._force_model_block(prop_config))
        lines.extend(self._report_block(report_path))
        lines.append("BeginMissionSequence;")
        for _, indices in zero:
            for index in indices:
                lines.extend(self._report_command(index, "HighForward", None))
        previous_offset = 0.0
        for offset, indices in positive:
            step_seconds = offset - previous_offset
            lines.append(
                "Propagate NumericalProp(HighForward) "
                f"{{HighForward.ElapsedSecs = {step_seconds:.12f}}};"
            )
            for index in indices:
                lines.extend(self._report_command(index, "HighForward", None))
            previous_offset = offset
        previous_offset = 0.0
        for offset, indices in negative:
            step_seconds = offset - previous_offset
            lines.append(
                "Propagate BackProp NumericalProp(HighBackward) "
                f"{{HighBackward.ElapsedSecs = {step_seconds:.12f}}};"
            )
            for index in indices:
                lines.extend(self._report_command(index, "HighBackward", None))
            previous_offset = offset
        return "\n".join(lines) + "\n"

    def _build_tle_script(
        self,
        tle_path: Path,
        catalog_id: str,
        tle_epoch: datetime,
        offsets: Sequence[float],
        prop_config: Any,
        report_path: Path,
    ) -> str:
        # A one-second SGP4 leg forces GMAT to materialize the TLE state at the
        # TLE epoch before either branch switches to numerical integration.
        initializer_seconds = 1.0
        initial_epoch = tle_epoch - timedelta(seconds=initializer_seconds)
        placeholder_state = np.array([7000.0, 0.0, 0.0, 0.0, 7.5, 0.0])
        zero, positive, negative = self._group_offsets(offsets)
        lines = [
            "% Generated TLE-seeded propagation-sensitivity experiment.",
            "% This output is not an independently determined precision orbit.",
        ]
        for name in ("HighForward", "HighBackward", "BaseForward", "BaseBackward"):
            lines.extend(
                self._spacecraft_block(
                    name,
                    initial_epoch,
                    placeholder_state,
                    prop_config,
                    tle_path=tle_path,
                    catalog_id=catalog_id,
                )
            )
        lines.extend(
            [
                "Create Propagator SGP4Prop;",
                "GMAT SGP4Prop.Type = SPICESGP4;",
                "GMAT SGP4Prop.StepSize = 60;",
            ]
        )
        lines.extend(self._force_model_block(prop_config))
        lines.extend(self._report_block(report_path))
        lines.append("BeginMissionSequence;")
        for name in ("HighForward", "HighBackward", "BaseForward", "BaseBackward"):
            lines.append(
                f"Propagate SGP4Prop({name}) "
                f"{{{name}.ElapsedSecs = {initializer_seconds:.12f}}};"
            )
        for _, indices in zero:
            for index in indices:
                lines.extend(self._report_command(index, "HighForward", "BaseForward"))
        previous_offset = 0.0
        for offset, indices in positive:
            step_seconds = offset - previous_offset
            lines.extend(
                [
                    "Propagate NumericalProp(HighForward) "
                    f"{{HighForward.ElapsedSecs = {step_seconds:.12f}}};",
                    "Propagate SGP4Prop(BaseForward) "
                    f"{{BaseForward.ElapsedSecs = {step_seconds:.12f}}};",
                ]
            )
            for index in indices:
                lines.extend(self._report_command(index, "HighForward", "BaseForward"))
            previous_offset = offset
        previous_offset = 0.0
        for offset, indices in negative:
            step_seconds = offset - previous_offset
            lines.extend(
                [
                    "Propagate BackProp NumericalProp(HighBackward) "
                    f"{{HighBackward.ElapsedSecs = {step_seconds:.12f}}};",
                    "Propagate BackProp SGP4Prop(BaseBackward) "
                    f"{{BaseBackward.ElapsedSecs = {step_seconds:.12f}}};",
                ]
            )
            for index in indices:
                lines.extend(self._report_command(index, "HighBackward", "BaseBackward"))
            previous_offset = offset
        return "\n".join(lines) + "\n"

    def _execute_script(
        self,
        script_text: str,
        expected_rows: int,
        expected_state_columns: int,
        *,
        tle_text: str | None = None,
    ) -> np.ndarray:
        _validate_settings(self.settings)
        temp_parent: Path | None = None
        if self.settings.keep_temporary_files:
            temp_parent = Path(
                tempfile.mkdtemp(prefix="gmat_orbit_", dir=str(Path(__file__).resolve().parent))
            )
            context: Any = _PersistentDirectory(temp_parent)
        else:
            context = tempfile.TemporaryDirectory(prefix="gmat_orbit_")

        with context as directory:
            work_dir = Path(directory)
            script_path = work_dir / "propagation.script"
            report_path = work_dir / "states.csv"
            log_path = work_dir / "gmat.log"
            if tle_text is not None:
                tle_path = work_dir / "input.tle"
                tle_path.write_text(tle_text, encoding="ascii", newline="\n")
                script_text = script_text.replace(
                    "__GMAT_TLE_PATH__", _gmat_path(tle_path)
                )
            # The script was built with a placeholder report path.  Replace only
            # that exact generated token before writing the runtime script.
            script_text = script_text.replace("__GMAT_REPORT_PATH__", _gmat_path(report_path))
            if "__GMAT_TLE_PATH__" in script_text:
                raise GMATPropagationError(
                    "Generated GMAT script references a TLE but no TLE text was supplied"
                )
            script_path.write_text(script_text, encoding="utf-8", newline="\n")

            executable_name = self.settings.executable.name.lower()
            command = [str(self.settings.executable)]
            if executable_name == "gmat.exe":
                command.extend(["--no_splash", "--minimize"])
            command.extend(
                [
                    "--run",
                    str(script_path),
                    "--exit",
                    "--logfile",
                    str(log_path),
                ]
            )
            startupinfo = None
            creationflags = 0
            if os.name == "nt":
                startupinfo = subprocess.STARTUPINFO()
                startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
                startupinfo.wShowWindow = subprocess.SW_HIDE
                creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            try:
                completed = subprocess.run(
                    command,
                    cwd=str(self.settings.root / "bin"),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=self.settings.timeout_seconds,
                    check=False,
                    shell=False,
                    startupinfo=startupinfo,
                    creationflags=creationflags,
                )
            except subprocess.TimeoutExpired as exc:
                raise GMATPropagationError(
                    f"GMAT propagation timed out after {self.settings.timeout_seconds:.1f}s"
                ) from exc
            except OSError as exc:
                raise GMATPropagationError(f"Unable to start GMAT: {exc}") from exc

            log_text = ""
            if log_path.is_file():
                log_text = log_path.read_text(encoding="utf-8", errors="replace")
            combined = "\n".join([completed.stdout or "", completed.stderr or "", log_text])
            success_markers = (
                "Successfully interpreted the script",
                "Mission run completed.",
            )
            fatal_markers = (
                "Cannot find the script",
                "Errors were found in the script",
                "**** ERROR ****",
                "Mission run failed",
            )
            if (
                completed.returncode != 0
                or any(marker not in combined for marker in success_markers)
                or any(marker in combined for marker in fatal_markers)
            ):
                tail = combined[-5000:].strip()
                raise GMATPropagationError(
                    "GMAT did not complete the generated mission successfully. "
                    f"returncode={completed.returncode}; diagnostics={tail}"
                )
            if not report_path.is_file():
                raise GMATPropagationError("GMAT completed without producing the state report")
            rows = self._parse_report(
                report_path,
                expected_rows=expected_rows,
                expected_state_columns=expected_state_columns,
            )
            if self.settings.keep_temporary_files:
                logger.info("Kept GMAT diagnostic files at %s", work_dir)
            return rows

    @staticmethod
    def _parse_report(
        report_path: Path,
        *,
        expected_rows: int,
        expected_state_columns: int,
    ) -> np.ndarray:
        parsed: list[list[float]] = []
        with report_path.open("r", encoding="utf-8", errors="replace") as stream:
            for line_number, line in enumerate(stream, start=1):
                stripped = line.strip()
                if not stripped:
                    continue
                try:
                    values = [float(value.strip()) for value in stripped.split(",")]
                except ValueError as exc:
                    raise GMATPropagationError(
                        f"GMAT report line {line_number} is not numeric: {stripped!r}"
                    ) from exc
                if len(values) != 1 + expected_state_columns:
                    raise GMATPropagationError(
                        f"GMAT report line {line_number} has {len(values)} columns; "
                        f"expected {1 + expected_state_columns}"
                    )
                parsed.append(values)
        if len(parsed) != expected_rows:
            raise GMATPropagationError(
                f"GMAT report has {len(parsed)} rows; expected exactly {expected_rows}"
            )
        array = np.asarray(parsed, dtype=np.float64)
        if not np.isfinite(array).all():
            raise GMATPropagationError("GMAT report contains non-finite values")
        indices_float = array[:, 0]
        indices = np.rint(indices_float).astype(np.int64)
        if not np.array_equal(indices_float, indices.astype(float)):
            raise GMATPropagationError("GMAT report contains non-integer sample indices")
        if sorted(indices.tolist()) != list(range(expected_rows)):
            raise GMATPropagationError(
                "GMAT report sample indices are missing, duplicated, or out of range"
            )
        ordered = np.empty((expected_rows, expected_state_columns), dtype=np.float64)
        ordered[indices] = array[:, 1:]
        return ordered

    def _runtime_provenance(
        self,
        inventory: dict[str, Any],
        prop_config: Any,
        *,
        initialization: str,
    ) -> dict[str, Any]:
        effective_degree = self.settings.gravity_degree if prop_config.include_j2 else 0
        effective_order = (
            min(self.settings.gravity_order, effective_degree)
            if prop_config.include_j2
            else 0
        )
        # Hash the physical/numerical contract, not machine-local execution
        # details such as installation path, timeout, or temporary-file policy.
        model_settings = {
            "gmat_version": inventory.get("version", "unknown"),
            "native_frame": GMAT_NATIVE_FRAME,
            "gravity_degree": effective_degree,
            "gravity_order": effective_order,
            "gravity_sha256": inventory.get("gravity_sha256"),
            "tide_model": "None",
            "atmosphere_model": (
                self.settings.atmosphere_model if prop_config.include_drag else "None"
            ),
            "space_weather_mode": (
                self.settings.space_weather_mode if prop_config.include_drag else None
            ),
            "f107": (
                self.settings.f107
                if prop_config.include_drag and self.settings.space_weather_mode == "constant"
                else None
            ),
            "f107a": (
                self.settings.f107a
                if prop_config.include_drag and self.settings.space_weather_mode == "constant"
                else None
            ),
            "magnetic_index": (
                self.settings.magnetic_index
                if prop_config.include_drag and self.settings.space_weather_mode == "constant"
                else None
            ),
            "integrator": self.settings.integrator,
            "error_control": "RSSStep",
            "initial_step_seconds": self.settings.initial_step_seconds,
            "minimum_step_seconds": self.settings.minimum_step_seconds,
            "maximum_step_seconds": self.settings.maximum_step_seconds,
            "accuracy": self.settings.accuracy,
            "max_step_attempts": self.settings.max_step_attempts,
            "relativistic_correction": self.settings.relativistic_correction,
            "srp_model": "Spherical" if prop_config.include_srp else None,
            "solar_flux_w_m2": 1367.0 if prop_config.include_srp else None,
            "eop_sha256": inventory.get("eop_sha256"),
            "leap_seconds_sha256": inventory.get("leap_seconds_sha256"),
            "nutation_sha256": inventory.get("nutation_sha256"),
            "icrf_sha256": inventory.get("icrf_sha256"),
            "planetary_ephemeris_sha256": (
                inventory.get("planetary_ephemeris_sha256")
                if prop_config.include_third_body or prop_config.include_srp
                else None
            ),
            "cssi_sha256": (
                inventory.get("cssi_sha256")
                if prop_config.include_drag and self.settings.space_weather_mode == "files"
                else None
            ),
            "schatten_sha256": (
                inventory.get("schatten_sha256")
                if prop_config.include_drag and self.settings.space_weather_mode == "files"
                else None
            ),
        }
        force_payload = {
            "include_harmonic_gravity": bool(prop_config.include_j2),
            "include_drag": bool(prop_config.include_drag),
            "include_srp": bool(prop_config.include_srp),
            "include_third_body": bool(prop_config.include_third_body),
            "mass_kg": (
                float(prop_config.mass_kg)
                if prop_config.include_drag or prop_config.include_srp
                else None
            ),
            "area_m2": (
                float(prop_config.cross_section_m2)
                if prop_config.include_drag or prop_config.include_srp
                else None
            ),
            "cd": float(prop_config.cd) if prop_config.include_drag else None,
            "cr": float(prop_config.cr) if prop_config.include_srp else None,
        }
        fingerprint = hashlib.sha256(
            json.dumps(
                {
                    "adapter_version": GMAT_ADAPTER_VERSION,
                    "settings": model_settings,
                    "force": force_payload,
                },
                sort_keys=True,
                default=str,
            ).encode("utf-8")
        ).hexdigest()
        return {
            "backend": self.backend_name,
            "backend_version": inventory.get("version", "unknown"),
            "adapter_version": GMAT_ADAPTER_VERSION,
            "initialization": initialization,
            "label_source": (
                GMAT_TLE_LABEL_SOURCE if initialization == "tle_sgp4_switch" else "external_state"
            ),
            "label_quality": (
                "experimental_tle_seeded"
                if initialization == "tle_sgp4_switch"
                else "caller_supplied_state"
            ),
            "state_frame": GMAT_NATIVE_FRAME,
            "native_state_frame": GMAT_NATIVE_FRAME,
            "baseline_frame": GMAT_NATIVE_FRAME,
            "frame_transform": "none_native_earthicrf_output",
            "time_scale": "UTC",
            "state_units": "km,km/s",
            "force_model_fingerprint": fingerprint,
            "gravity_model": Path(self.settings.gravity_file).name,
            "gravity_degree": effective_degree,
            "gravity_order": effective_order,
            "atmosphere_model": (
                self.settings.atmosphere_model if prop_config.include_drag else "None"
            ),
            "space_weather_mode": self.settings.space_weather_mode,
            # A fingerprint proves equality but cannot explain why two
            # satellites use different ballistic or SRP assumptions.
            "force_model": force_payload,
            "environment": inventory,
        }

    @property
    def last_provenance(self) -> dict[str, Any]:
        return dict(self._last_provenance or {})

    def propagate(
        self,
        initial_state: np.ndarray,
        epoch: datetime,
        time_points: Sequence[datetime],
        prop_config: Any,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Propagate a caller-supplied osculating EarthICRF state."""

        epoch = _as_utc(epoch, name="epoch")
        effective_epoch = _quantize_gmat_epoch(epoch)
        if effective_epoch != epoch:
            raise GMATPropagationError(
                "GMAT direct-state epochs must be aligned to one millisecond; "
                f"got {epoch.isoformat()}. Round the state epoch only if the state itself "
                "has been estimated at that rounded epoch."
            )
        times = _normalize_times(time_points)
        if not times:
            return np.empty((0, 3)), np.empty((0, 3))
        state = np.asarray(initial_state, dtype=float)
        if state.shape != (6,) or not np.isfinite(state).all():
            raise ValueError("initial_state must be a finite shape-(6,) vector")
        inventory = self._validate_environment_dates(
            [epoch, *times], prop_config=prop_config
        )
        offsets = _continuous_tt_offsets(effective_epoch, times)
        placeholder = Path("__GMAT_REPORT_PATH__")
        script = self._build_state_script(
            state, effective_epoch, offsets, prop_config, placeholder
        )
        states = self._execute_script(script, len(times), expected_state_columns=6)
        self._last_provenance = self._runtime_provenance(
            inventory, prop_config, initialization="external_state"
        )
        return states[:, :3], states[:, 3:]

    def propagate_from_tle_with_baseline(
        self,
        tle_line1: str,
        tle_line2: str,
        sat_name: str,
        time_points: Sequence[datetime],
        prop_config: Any,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Run the explicitly enabled TLE-seeded GMAT sensitivity experiment."""

        del sat_name
        self.validate_tle_label_generation()
        if "\n" in tle_line1 or "\r" in tle_line1 or "\n" in tle_line2 or "\r" in tle_line2:
            raise ValueError("TLE lines must not contain embedded newlines")
        if not tle_line1.startswith("1 ") or not tle_line2.startswith("2 "):
            raise ValueError("Expected standard TLE line 1 and line 2 records")
        catalog_1 = tle_line1[2:7].strip()
        catalog_2 = tle_line2[2:7].strip()
        if not catalog_1 or catalog_1 != catalog_2:
            raise ValueError("TLE line catalog identifiers do not match")

        from skyfield.api import EarthSatellite, load

        times = _normalize_times(time_points)
        if not times:
            empty = np.empty((0, 3))
            return empty, empty.copy(), empty.copy(), empty.copy()
        ts = load.timescale()
        satellite = EarthSatellite(tle_line1, tle_line2, catalog_1, ts)
        tle_epoch = satellite.epoch.utc_datetime().astimezone(timezone.utc)
        effective_tle_epoch = _quantize_gmat_epoch(tle_epoch)
        offsets = _continuous_tt_offsets(effective_tle_epoch, times)
        inventory = self._validate_environment_dates(
            [tle_epoch, *times], prop_config=prop_config
        )

        placeholder = Path("__GMAT_REPORT_PATH__")
        script = self._build_tle_script(
            Path("__GMAT_TLE_PATH__"),
            catalog_1,
            effective_tle_epoch,
            offsets,
            prop_config,
            placeholder,
        )
        states = self._execute_script(
            script,
            len(times),
            expected_state_columns=12,
            tle_text=f"GMATSat\n{tle_line1}\n{tle_line2}\n",
        )

        high = states[:, :6]
        baseline = states[:, 6:]
        self._last_provenance = self._runtime_provenance(
            inventory, prop_config, initialization="tle_sgp4_switch"
        )
        self._last_provenance["source_tle_epoch_utc"] = tle_epoch.isoformat()
        self._last_provenance["effective_gmat_epoch_utc"] = (
            effective_tle_epoch.isoformat()
        )
        self._last_provenance["epoch_quantization_seconds"] = (
            effective_tle_epoch - tle_epoch
        ).total_seconds()
        return high[:, :3], high[:, 3:], baseline[:, :3], baseline[:, 3:]

    def propagate_from_tle(
        self,
        tle_line1: str,
        tle_line2: str,
        sat_name: str,
        time_points: Sequence[datetime],
        prop_config: Any,
    ) -> tuple[np.ndarray, np.ndarray]:
        positions, velocities, _, _ = self.propagate_from_tle_with_baseline(
            tle_line1, tle_line2, sat_name, time_points, prop_config
        )
        return positions, velocities


class _PersistentDirectory:
    """Context manager matching TemporaryDirectory while intentionally retaining files."""

    def __init__(self, path: Path):
        self.path = path

    def __enter__(self) -> str:
        return str(self.path)

    def __exit__(self, exc_type, exc, traceback) -> bool:
        if exc_type is not None:
            logger.error(
                "Kept GMAT diagnostic files after failure at %s", self.path
            )
        return False


if __name__ == "__main__":
    try:
        details = probe_gmat()
    except (GMATPropagationError, ValueError) as exc:
        logger.error("GMAT probe failed: %s", exc)
        raise SystemExit(1) from exc
    logger.info("GMAT probe: %s", json.dumps(details, ensure_ascii=False, sort_keys=True))
