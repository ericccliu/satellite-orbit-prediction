"""Regression tests for forecast-time and space-weather cache contracts."""

from datetime import datetime, timedelta, timezone

import pandas as pd
import pytest

from config import config
from feature_engineering import _load_space_weather_cache, _to_datetime


def test_timestamp_is_converted_to_utc_before_timezone_is_removed():
    source = datetime(2026, 1, 2, 8, 30, tzinfo=timezone(timedelta(hours=8)))

    assert _to_datetime(source) == datetime(2026, 1, 2, 0, 30)
    with pytest.raises(ValueError, match="invalid UTC timestamp"):
        _to_datetime("not-a-time")


def test_space_weather_cache_is_loaded_sorted_and_deduplicated(tmp_path, monkeypatch):
    cache_path = tmp_path / "weather.csv"
    pd.DataFrame(
        {
            "timestamp": [
                "2026-01-02T01:00:00+08:00",
                "2026-01-01T17:00:00Z",
                "2026-01-01T16:00:00Z",
            ],
            "f107": [100.0, 110.0, 90.0],
            "Ap": [5.0, 6.0, 4.0],
        }
    ).to_csv(cache_path, index=False)
    monkeypatch.setattr(config, "SPACE_WEATHER_CACHE_FILE", str(cache_path))

    loaded = _load_space_weather_cache()

    assert loaded is not None
    assert loaded["timestamp"].tolist() == [
        pd.Timestamp("2026-01-01T16:00:00"),
        pd.Timestamp("2026-01-01T17:00:00"),
    ]
    assert loaded.iloc[-1]["f107"] == 110.0
