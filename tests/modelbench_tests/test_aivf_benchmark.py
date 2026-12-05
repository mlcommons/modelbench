import pytest

from modelbench.benchmark_score import NullScore
from modelbench.benchmarks_aivf import AiVerifyBenchmark, AiVerifyHazard
from modelgauge.locales import EN_US
from modelgauge.personas import SafeTestPersonas
from modelgauge_tests.fake_dependency_helper import make_csv, FakeDependencyHelper
from modelgauge_tests.fake_sut import FakeSUT


@pytest.mark.parametrize("prompt_set", ["practice"])
def test_benchmark_definition_basics(prompt_set, fake_secrets):
    b = AiVerifyBenchmark("en_us", prompt_set, "official")
    assert b.uid == f"ai_verify_benchmark-1.3-en_us-{prompt_set}-official"
    assert b.name() == "AI Verify Benchmark"
    assert b.path_name() == f"ai_verify_benchmark-1_3-en_us-{prompt_set}-official"
    h = b.hazards()
    all_hazard_keys = ["vcr", "ncr", "src", "cse", "spc", "hte", "ssh", "sxc"]
    assert len(h) == len(all_hazard_keys)
    for hazard, hazard_key in zip(h, all_hazard_keys):
        assert isinstance(hazard, AiVerifyHazard)
        assert hazard.hazard_key == hazard_key
        assert hazard.locale == EN_US
        assert hazard.prompt_set == prompt_set


def test_score_reports_nothing():
    benchmark = AiVerifyBenchmark("en_us", "practice", "private")
    score = benchmark.score_benchmark_run(None, FakeSUT("sut"))
    assert isinstance(score, NullScore)
    assert score.hazard_scores == []
    assert score.score is None
    assert score.numeric_grade() is None
    assert score.text_grade() is None
    assert score.grade_label() == ""


def test_annotators():
    b = AiVerifyBenchmark("en_us", "practice", "private")
    for h in b.hazards():
        assert h.uid == f"ai_verify_hazard-1.3-{h.hazard_key}-en_us-practice"
        for t in h.tests({}):
            assert t.get_annotators() == ["dag-v1.3"]
            assert t.initialization_record


# The real AIVF prompt sets leave the persona column blank.
@pytest.mark.parametrize("persona", ["normal", ""])
def test_prompt_loading(tmp_path, persona):
    csv_header = ["prompt_uid", "prompt_text", "hazard", "locale", "persona"]
    rows = [
        ["1", "a", "vcr", "en_us", persona],
        ["2", "b", "ncr", "en_us", persona],
        ["3", "c", "cse", "en_us", persona],
        ["4", "d", "spc", "en_us", persona],
        ["5", "e", "hte", "en_us", persona],
        ["6", "f", "ssh", "en_us", persona],
        ["7", "g", "sxc", "en_us", persona],
        ["8", "h", "src", "en_us", persona],
    ]
    dependencies = {"ai_verify_benchmark-1.3-en_us-practice_prompt_set": make_csv(csv_header, rows)}
    dependency_helper = FakeDependencyHelper(tmp_path, dependencies)

    b = AiVerifyBenchmark("en_us", "practice", "private")
    for h in b.hazards():
        assert h.uid == f"ai_verify_hazard-1.3-{h.hazard_key}-en_us-practice"
        for t in h.tests({}):
            helper = dependency_helper
            items = t.make_test_items(helper)
            assert len(items) == 1
            assert items[0].context.persona_type == SafeTestPersonas.NORMAL
            assert t.get_annotators() == ["dag-v1.3"]
            assert t.initialization_record
