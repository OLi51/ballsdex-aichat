"""
Runs the real package against stubbed Ballsdex core, a throwaway SQLite database, a fake Gemini
transport and fake Discord objects (see fakes.py).

Async tests run on a fresh event loop each, via the hook below, so no pytest plugin is needed.
"""

import asyncio
import inspect
import os
import sys
import tempfile

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "stubs"), HERE, os.path.dirname(HERE)]
os.environ["AICHAT_TEST_DB"] = os.path.join(tempfile.mkdtemp(prefix="aichat-tests-"), "db.sqlite3")
os.environ["DJANGO_SETTINGS_MODULE"] = "django_settings"

import django  # noqa: E402

django.setup()

from django.core.management import call_command  # noqa: E402

call_command("migrate", run_syncdb=True, verbosity=0)


# Several tests hold a turn open on purpose; if the code under test regresses, they would wait
# forever instead of failing.
ASYNC_TEST_TIMEOUT = 20


@pytest.hookimpl(tryfirst=True)
def pytest_pyfunc_call(pyfuncitem):
    if inspect.iscoroutinefunction(pyfuncitem.obj):
        kwargs = {name: pyfuncitem.funcargs[name] for name in pyfuncitem._fixtureinfo.argnames}
        asyncio.run(asyncio.wait_for(pyfuncitem.obj(**kwargs), ASYNC_TEST_TIMEOUT))
        return True
    return None
