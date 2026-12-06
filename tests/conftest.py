"""Shared fixtures.

The API now writes an audit row for every prediction. This session-wide patch
points the SQLite layer at a temp file so no test run touches the developer's
real ``data/processed/university_lms.db``. Tests that need a fresh database
override it again per test with ``monkeypatch``.
"""
import pytest

from src.data import lms_db


@pytest.fixture(scope="session", autouse=True)
def _isolated_lms_db(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setattr(lms_db, "LMS_DB_PATH", tmp_path_factory.mktemp("lms") / "university_lms.db")
    yield
    mp.undo()
