import pytest
from hot_worker import recipe


@pytest.fixture(autouse=True)
def _no_context_unless_a_test_asks(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(recipe, "SURROUND", 0)  # the recipe's 32 px of the map around a tile are made of the stored 256 px tiles; most tests make small ones
