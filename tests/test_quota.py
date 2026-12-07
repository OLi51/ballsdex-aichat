"""Quota bookkeeping that doesn't need a whole turn to test."""

from fakes import api_error, err429

from aichat.ext.client import is_key_error
from aichat.ext.quota import CHAIN_PROBE_INTERVAL, DailyBudget, is_daily_quota_error


def test_daily_and_per_minute_quota_errors_are_told_apart():
    assert is_daily_quota_error(err429(per_day=True))
    assert not is_daily_quota_error(err429(per_day=False))
    assert not is_daily_quota_error(api_error(500, "PerDay in the message is not a 429"))


def test_key_errors():
    assert is_key_error(api_error(401))
    assert is_key_error(api_error(403))
    assert is_key_error(api_error(400, "API key not valid. Please pass a valid API key.", reason="API_KEY_INVALID"))
    assert not is_key_error(api_error(400, "Function calling is not enabled for this model"))
    assert not is_key_error(api_error(404))
    assert not is_key_error(err429(per_day=True))


def test_chain_spent_allows_one_probe_per_interval():
    budget = DailyBudget()
    budget._exhausted = {"a", "b"}
    assert not budget.chain_spent(["a", "b"])  # nothing probed since start: probe now
    assert budget.chain_spent(["a", "b"])
    assert not budget.chain_spent(["a", "b", "c"])  # c is still fine
    budget._last_probe -= CHAIN_PROBE_INTERVAL
    assert not budget.chain_spent(["a", "b"])
    assert budget.chain_spent(["a", "b"])
    assert not budget.chain_spent([])
