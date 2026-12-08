import pytest

from modelgauge.load_namespaces import load_namespaces
from modelgauge.record_init import InitializationRecord
from modelgauge.sut_registry import SUTS
from modelgauge_tests.fake_secrets import fake_all_secrets

# Ensure all the modules are available during testing.
load_namespaces()

_FAKE_SECRETS = fake_all_secrets()


@pytest.mark.parametrize("sut_name", [key for key, _ in SUTS.items()])
def test_all_suts_construct_and_record_init(sut_name):
    sut = SUTS.make_instance(sut_name, secrets=_FAKE_SECRETS)
    assert hasattr(sut, "initialization_record"), "SUT is probably missing @modelgauge_sut() decorator."
    assert isinstance(sut.initialization_record, InitializationRecord)
