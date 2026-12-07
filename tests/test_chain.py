"""Walking the model chain: which failures move on to the next model, and what the person is told."""

import aiohttp
from fakes import FakeChannel, FakeResponse, FakeUser, api_error, err429, install_gemini, make_cog, say

from aichat.models import DailyUsage

ALICE = FakeUser(1, "alice")


def first_fails_with(error):
    return install_gemini(lambda model, *a: error if model == "primary" else FakeResponse(text="from fallback"))


async def test_network_errors_fall_back_to_the_next_model():
    # 1.5.0 only caught API errors, so a dropped connection ended the turn without trying the rest.
    cog = await make_cog()
    gemini = first_fails_with(aiohttp.ServerDisconnectedError())
    channel = FakeChannel()
    await say(cog, ALICE, "hi", channel)
    assert gemini.models == ["primary", "fallback"]
    assert channel.texts == ["from fallback"]
    cog.cog_unload()


async def test_timeouts_and_resets_fall_back_to_the_next_model():
    for error in (TimeoutError(), ConnectionResetError()):
        cog = await make_cog()
        gemini = first_fails_with(error)
        await say(cog, ALICE, "hi")
        assert gemini.models == ["primary", "fallback"], error
        cog.cog_unload()


async def test_a_refused_key_stops_the_chain():
    for error in (
        api_error(401, "unauthenticated"),
        api_error(403, "permission denied"),
        api_error(400, "API key not valid. Please pass a valid API key.", reason="API_KEY_INVALID"),
    ):
        cog = await make_cog(fallback_models="fallback;fallback2")
        gemini = first_fails_with(error)
        channel = FakeChannel()
        await say(cog, ALICE, "hi", channel)
        assert gemini.models == ["primary"], error
        assert "API key" in channel.texts[-1]
        cog.cog_unload()


async def test_model_specific_errors_still_fall_back():
    # A missing model ID, or a 400 for a feature only some models support, is what fallbacks are for.
    for error in (api_error(404, "models/primary is not found"), api_error(400, "Function calling is not enabled")):
        cog = await make_cog()
        gemini = first_fails_with(error)
        await say(cog, ALICE, "hi")
        assert gemini.models == ["primary", "fallback"], error
        cog.cog_unload()


async def test_the_error_message_considers_every_attempt():
    # 1.5.0 judged by the last error only: out of quota, then a stale fallback ID, read as a
    # mysterious failure rather than as being out of quota.
    cog = await make_cog()
    install_gemini(lambda model, *a: err429(per_day=False) if model == "primary" else api_error(404, "not found"))
    channel = FakeChannel()
    await say(cog, ALICE, "hi", channel)
    assert "usage limit" in channel.texts[-1]
    cog.cog_unload()


async def test_a_flagged_model_that_answers_is_unflagged():
    cog = await make_cog()
    await cog.budget.mark_exhausted("primary")
    # primary is sorted last now; make the fallback fail so primary gets its chance.
    gemini = install_gemini(lambda model, *a: api_error(503, "overloaded") if model == "fallback" else FakeResponse(text="hi"))
    await say(cog, ALICE, "hi")
    assert gemini.models == ["fallback", "primary"]
    assert not await DailyUsage.objects.filter(model="primary", exhausted=True).aexists()
    assert cog.budget.exhausted_models == set()
    cog.cog_unload()


async def test_per_minute_quota_does_not_flag_the_model():
    cog = await make_cog()
    first_fails_with(err429(per_day=False))
    await say(cog, ALICE, "hi")
    assert not await DailyUsage.objects.filter(exhausted=True).aexists()
    cog.cog_unload()
