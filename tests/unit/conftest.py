import pytest


@pytest.fixture(autouse=True)
def _own_other_names_cache(tmp_path, monkeypatch):
    """task_planning.planner.other_names stores answers in outputs/: a test's fake answers go to its own file."""
    monkeypatch.setenv("SGN_OTHER_NAMES_CACHE", str(tmp_path / "other_names_cache.json"))
