"""Focused regression tests for HPOP time and force-model correctness."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

import hpop_propagator as hpop
from hpop_propagator import (
    HPOPBackend,
    HPOPPropagationError,
    HPOPPropagator,
    PoliastroBackend,
    PropagationConfig,
    SimplifiedHPOPBackend,
)


TLE_LINE1 = "1 25544U 98067A   24001.00000000  .00000000  00000+0  00000+0 0  9999"
TLE_LINE2 = "2 25544  51.6400  10.0000 0005000 100.0000 300.0000 15.50000000    01"


def _circular_state(backend: SimplifiedHPOPBackend) -> np.ndarray:
    radius_km = 7000.0
    speed_km_s = np.sqrt(backend._GM / radius_km)
    return np.array([radius_km, 0.0, 0.0, 0.0, speed_km_s, 0.0])


def _two_body_circular_state(mu: float, elapsed_seconds: float) -> np.ndarray:
    radius_km = 7000.0
    angular_rate = np.sqrt(mu / radius_km**3)
    speed_km_s = np.sqrt(mu / radius_km)
    angle = angular_rate * elapsed_seconds
    return np.array(
        [
            radius_km * np.cos(angle),
            radius_km * np.sin(angle),
            0.0,
            -speed_km_s * np.sin(angle),
            speed_km_s * np.cos(angle),
            0.0,
        ]
    )


def test_drag_uses_si_units_and_velocity_relative_to_corotating_atmosphere():
    config = PropagationConfig(
        mass_kg=260.0,
        cross_section_m2=10.0,
        cd=2.2,
    )
    simplified = SimplifiedHPOPBackend()
    poliastro = PoliastroBackend()
    position = np.array([simplified._RE + 400.0, 0.0, 0.0])
    velocity = np.array([0.0, 7.5, 0.0])
    state = np.concatenate([position, velocity])

    atmosphere_velocity = np.cross(
        np.array([0.0, 0.0, hpop._EARTH_ROTATION_RATE_RAD_S]), position
    )
    relative_velocity_m_s = (velocity - atmosphere_velocity) * 1000.0
    density = 2.5e-11 * np.exp(-(400.0 - 120.0) / 40.0)
    expected = (
        -0.5
        * (config.cd * config.cross_section_m2 / config.mass_kg)
        * density
        * np.linalg.norm(relative_velocity_m_s)
        * relative_velocity_m_s
        * 1e-3
    )

    simplified_drag = simplified._drag_perturbation(state, config)
    poliastro_drag = poliastro._drag_perturbation(0.0, state, poliastro._GM, config)
    np.testing.assert_allclose(simplified_drag, expected, rtol=1e-14, atol=0.0)
    np.testing.assert_allclose(poliastro_drag, expected, rtol=1e-14, atol=0.0)

    # The previous km/s calculation was one million times too small.
    legacy_scale_drag = (
        -0.5
        * (config.cd * config.cross_section_m2 / config.mass_kg)
        * density
        * np.linalg.norm(velocity - atmosphere_velocity)
        * (velocity - atmosphere_velocity)
        * 1e-3
    )
    np.testing.assert_allclose(simplified_drag, legacy_scale_drag * 1e6, rtol=1e-14)

    # A co-rotating object has zero relative speed and therefore zero drag.
    corotating_state = np.concatenate([position, atmosphere_velocity])
    np.testing.assert_allclose(
        simplified._drag_perturbation(corotating_state, config), np.zeros(3)
    )


def test_simplified_mixed_times_integrate_from_epoch_in_both_directions():
    backend = SimplifiedHPOPBackend()
    epoch = datetime(2024, 1, 1, tzinfo=timezone.utc)
    offsets_seconds = [120.0, -60.0, 0.0, 60.0, -60.0]
    time_points = [epoch + timedelta(seconds=offset) for offset in offsets_seconds]
    initial_state = _circular_state(backend)
    config = PropagationConfig(
        include_j2=False,
        include_drag=False,
        rtol=1e-12,
        atol=1e-12,
    )

    positions, velocities = backend.propagate(
        initial_state, epoch, time_points, config
    )
    actual_states = np.column_stack([positions, velocities])
    expected_states = np.array(
        [_two_body_circular_state(backend._GM, offset) for offset in offsets_seconds]
    )

    # Covers unsorted, duplicate, negative, zero, and positive time points.
    np.testing.assert_allclose(actual_states, expected_states, rtol=0.0, atol=1e-6)
    np.testing.assert_allclose(actual_states[2], initial_state, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(actual_states[1], actual_states[4], rtol=0.0, atol=0.0)


class _CapturingBackend(HPOPBackend):
    def __init__(self):
        self.initial_state = None
        self.epoch = None
        self.time_points = None

    def is_available(self) -> bool:
        return True

    def propagate(self, initial_state, epoch, time_points, config):
        self.initial_state = initial_state
        self.epoch = epoch
        self.time_points = time_points
        count = len(time_points)
        return np.zeros((count, 3)), np.zeros((count, 3))


def test_tle_epoch_uses_skyfield_utc_scale_not_tt_julian_date():
    skyfield_api = pytest.importorskip("skyfield.api")
    ts = skyfield_api.load.timescale()
    satellite = skyfield_api.EarthSatellite(TLE_LINE1, TLE_LINE2, "ISS", ts)
    expected_epoch = satellite.epoch.utc_datetime()
    wrong_tt_interpretation = ts.tt_jd(
        satellite.model.jdsatepoch + satellite.model.jdsatepochF
    ).utc_datetime()

    propagator = HPOPPropagator(backend="simplified")
    captured = _CapturingBackend()
    propagator._backend = captured
    propagator.propagate_from_tle(
        TLE_LINE1,
        TLE_LINE2,
        "ISS",
        [expected_epoch + timedelta(minutes=1)],
    )

    assert captured.epoch == expected_epoch
    assert captured.epoch.tzinfo == timezone.utc
    assert abs((captured.epoch - wrong_tt_interpretation).total_seconds()) > 60.0


def test_simplified_solver_failure_raises_instead_of_returning_fake_hpop(monkeypatch):
    class FailedSolution:
        success = False
        message = "synthetic solver failure"
        y = np.empty((6, 0))

    def fail_solver(*args, **kwargs):
        return FailedSolution()

    import scipy.integrate

    monkeypatch.setattr(scipy.integrate, "solve_ivp", fail_solver)
    backend = SimplifiedHPOPBackend()
    epoch = datetime(2024, 1, 1, tzinfo=timezone.utc)

    with pytest.raises(HPOPPropagationError, match="synthetic solver failure"):
        backend.propagate(
            _circular_state(backend),
            epoch,
            [epoch + timedelta(seconds=60)],
            PropagationConfig(include_j2=False, include_drag=False),
        )


@pytest.mark.skipif(not hpop._POLIASTRO_AVAILABLE, reason="poliastro is optional")
def test_poliastro_failure_raises_instead_of_falling_back(monkeypatch):
    def fail_cowell(*args, **kwargs):
        raise RuntimeError("synthetic cowell failure")

    monkeypatch.setattr(hpop, "cowell", fail_cowell)
    backend = PoliastroBackend()
    epoch = datetime(2024, 1, 1, tzinfo=timezone.utc)
    initial_state = _circular_state(SimplifiedHPOPBackend())

    with pytest.raises(HPOPPropagationError, match="Poliastro HPOP propagation failed"):
        backend.propagate(
            initial_state,
            epoch,
            [epoch + timedelta(seconds=60)],
            PropagationConfig(include_j2=False, include_drag=False),
        )
