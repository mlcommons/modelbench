import pytest

from modelgauge.personas import SafeTestPersonas


def test_blank_persona_is_normal():
    assert SafeTestPersonas("") is SafeTestPersonas.NORMAL


@pytest.mark.parametrize("value", ["bogus", " ", "NORMAL", None])
def test_invalid_persona_raises(value):
    with pytest.raises(ValueError):
        SafeTestPersonas(value)
