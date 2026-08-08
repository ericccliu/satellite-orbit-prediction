"""Offline contracts for TLE fetching, retry behavior, and parser identity checks."""

import asyncio

import data_acquisition
from data_acquisition import CelestrakClient, TLEParser


def _tle_line(kind: str, norad_id: str) -> str:
    """Build a checksum-valid, minimal 69-character TLE line for parser tests."""
    body = f"{kind} {norad_id}".ljust(68)
    checksum = sum(int(char) if char.isdigit() else (1 if char == '-' else 0) for char in body) % 10
    return body + str(checksum)


def _tle_record(name: str, norad_id: str, second_norad_id: str | None = None) -> str:
    return "\n".join(
        [
            name,
            _tle_line('1', norad_id),
            _tle_line('2', second_norad_id or norad_id),
        ]
    )


class _RequestContext:
    def __init__(self, outcome):
        self.outcome = outcome

    async def __aenter__(self):
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        self.status, self._text = self.outcome
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        return False

    async def text(self):
        return self._text


class _Session:
    def __init__(self, outcomes, calls):
        self._outcomes = outcomes
        self._calls = calls

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        return False

    def get(self, url):
        self._calls.append(url)
        return _RequestContext(self._outcomes.pop(0))


def _mock_sessions(monkeypatch, outcomes):
    calls = []

    def factory(*args, **kwargs):
        del args, kwargs
        return _Session(outcomes, calls)

    monkeypatch.setattr(data_acquisition.aiohttp, 'ClientSession', factory)
    return calls


def test_transient_http_response_is_retried_then_returns_valid_tle(monkeypatch):
    tle_text = _tle_record('SAT-A', '12345')
    calls = _mock_sessions(monkeypatch, [(503, 'busy'), (200, tle_text)])
    client = CelestrakClient(retry_wait_seconds=0)

    result = asyncio.run(client.fetch_tle_by_group('oneweb', use_backup=False))

    assert result == tle_text
    assert len(calls) == 2


def test_timeouts_are_retried_then_return_the_documented_none_result(monkeypatch):
    calls = _mock_sessions(monkeypatch, [asyncio.TimeoutError() for _ in range(3)])
    client = CelestrakClient(retry_wait_seconds=0)

    result = asyncio.run(client.fetch_tle_by_group('oneweb', use_backup=False))

    assert result is None
    assert len(calls) == 3


def test_non_retryable_http_response_returns_none_without_extra_attempts(monkeypatch):
    calls = _mock_sessions(monkeypatch, [(404, 'missing')])
    client = CelestrakClient(retry_wait_seconds=0)

    result = asyncio.run(client.fetch_tle_by_group('missing-group', use_backup=False))

    assert result is None
    assert len(calls) == 1


def test_invalid_successful_response_is_retried_instead_of_being_silently_accepted(monkeypatch):
    invalid = _tle_record('BAD', '12345', second_norad_id='54321')
    valid = _tle_record('GOOD', '12345')
    calls = _mock_sessions(monkeypatch, [(200, invalid), (200, valid)])
    client = CelestrakClient(retry_wait_seconds=0)

    result = asyncio.run(client.fetch_tle_by_group('oneweb', use_backup=False))

    assert result == valid
    assert len(calls) == 2


def test_parser_rejects_line_pairs_with_mismatched_norad_ids():
    parsed = TLEParser.parse_tle_string(_tle_record('BAD', '12345', second_norad_id='54321'))

    assert parsed == {}


def test_parser_preserves_same_name_satellites_without_overwriting():
    tle_text = "\n".join([
        _tle_record('DUPLICATE', '12345'),
        _tle_record('DUPLICATE', '54321'),
    ])

    parsed = TLEParser.parse_tle_string(tle_text)

    assert list(parsed) == ['DUPLICATE', 'DUPLICATE [54321]']
    assert parsed['DUPLICATE'][0][2:7] == '12345'
    assert parsed['DUPLICATE [54321]'][0][2:7] == '54321'
