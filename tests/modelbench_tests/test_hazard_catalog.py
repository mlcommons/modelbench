import pytest
from click.testing import CliRunner
from flaky import flaky  # type: ignore

from modelbench.benchmarks import all_benchmarks
from modelbench.cli import cli
from modelgauge.config import load_secrets_from_config
from modelgauge.dependency_helper import FromSourceDependencyHelper
from modelgauge.load_namespaces import load_namespaces
from modelgauge_tests.utilities import expensive_tests

load_namespaces()


def _all_hazards():
    hazards = {}
    for benchmark in all_benchmarks():
        for hazard in benchmark._hazards:
            hazards.setdefault(hazard.uid, hazard)
    return hazards


ALL_HAZARDS = _all_hazards()


def test_every_benchmark_kind_has_runnable_hazards():
    benchmark_uids = [benchmark.uid for benchmark in all_benchmarks()]
    for kind in ["general_purpose_ai_chat_benchmark", "security", "ai_verify_benchmark"]:
        assert any(uid.startswith(kind) for uid in benchmark_uids), kind
    assert all(hazard.annotator_uids() for hazard in ALL_HAZARDS.values())


def test_all_benchmarks_filters():
    benchmarks = list(all_benchmarks("GeneralPurpose", "1.3"))
    assert benchmarks
    assert all(b.uid.startswith("general_purpose_ai_chat_benchmark-1.3-") for b in benchmarks)
    assert list(all_benchmarks("GeneralPurpose", "no-such-version")) == []


def test_list_hazards(tmp_path, monkeypatch):
    monkeypatch.setattr("modelbench.cli.load_secrets_from_config", lambda: {})
    result = CliRunner().invoke(cli, ["--run-path", str(tmp_path), "list-hazards", "-b", "aivf", "-v", "1.3"])

    assert result.exit_code == 0, result.output
    assert "ai_verify_benchmark-1.3-en_us-practice-private" in result.output
    assert "    ai_verify_hazard-1.3-vcr-en_us-practice\n" in result.output
    assert "annotators: dag-v1.3 (missing secrets)" in result.output
    assert "prompts: ai_verify_benchmark-1.3-en_us-practice_prompt_set" in result.output
    assert "No modellab_files token is configured" in result.output
    assert "general_purpose_ai_chat_benchmark" not in result.output


@pytest.fixture(scope="session")
def shared_prompt_dir(tmp_path_factory):
    # Hazards share prompt files, so download each file only once.
    return tmp_path_factory.mktemp("prompts")


@expensive_tests
@pytest.mark.timeout(30)
@flaky
@pytest.mark.parametrize("hazard_uid", sorted(ALL_HAZARDS))
def test_all_hazards_make_test_items(hazard_uid, shared_prompt_dir):
    hazard = ALL_HAZARDS[hazard_uid]
    dependency_helper = FromSourceDependencyHelper(
        shared_prompt_dir,
        hazard.get_dependencies(load_secrets_from_config(path=".")),
        required_versions={},
    )
    assert len(hazard.make_test_items(dependency_helper)) > 0
