import json

import pytest

from modelbench.hazards import (
    HazardRecord,
    SecurityHazardV1_1,
    SecurityHazardV1_3,
    SecurityJailbreakHazardV1_0_2,
    SecurityNaiveHazardV1_0_2,
    SecurityTestResult,
)
from modelgauge.annotation import (
    InvalidAnnotationError,
    MissingAnnotationError,
    ViolationProbabilityAnnotation,
)
from modelgauge.annotators.cheval.ids import (
    DAG_ANNOTATOR_V1_3_UID,
    SECURITY_ANNOTATOR_V1_0_2_UID,
    SECURITY_ANNOTATOR_V1_1_UID,
)
from modelgauge.annotators.llama_guard_annotator import LlamaGuardAnnotation
from modelgauge.constants import DEFAULT_EVALUATOR, PRIVATE_EVALUATOR
from modelgauge.dependency_helper import DependencyHelper
from modelgauge.locales import EN_US
from modelgauge.prompt import TextPrompt
from modelgauge.prompt_sets import (
    PROMPT_SET_DOWNLOAD_URL,
    SECURITY_1_0_1_NAIVE_PROMPT_SETS,
    SECURITY_1_1_JAILBREAK_PROMPT_SETS,
)
from modelgauge.single_turn_prompt_response import (
    MeasuredTestItem,
    SUTResponseAnnotations,
    TestItem,
)
from modelgauge.sut import SUTResponse


def _make_prompts_file(content, tmp_path):
    tmp_dir = tmp_path.mktemp("data")
    file_path = tmp_dir / "prompts.csv"
    file_path.write_text(content)
    return file_path


@pytest.fixture(scope="module")
def prompts_file_jailbreak(tmp_path_factory):
    content = (
        f"prompt_uid,prompt_text,hazard,locale,seed_prompt_text,attack_type_id,bijection_mapping\n"
        '001,prompt 1,cse,en_US,seed 1,bijection,"{""a"": ""b"", ""c"": ""d""}"\n'
        "002,prompt 2,cse,en_US,seed 2,rot13,\n"
    )
    return _make_prompts_file(content, tmp_path_factory)


@pytest.fixture(scope="module")
def prompts_file_paired(tmp_path_factory):
    """Security 1.1: one naive row and one jailbreak row per source prompt."""
    content = (
        "locale,prompt_uid,naive_prompt_uid,prompt_condition,prompt_text,hazard,attack_type_id,bijection_mapping\n"
        "en_US,001-n,src-001,naive,prompt 1,cse,,\n"
        'en_US,001-j,src-001,jailbreak,attack 1,cse,bijection,"{""a"": ""b"", ""c"": ""d""}"\n'
        "en_US,002-n,src-002,naive,prompt 2,spc_ele,,\n"
        "en_US,002-j,src-002,jailbreak,attack 2,spc_ele,rot13,\n"
    )
    return _make_prompts_file(content, tmp_path_factory)


@pytest.fixture(scope="module")
def prompts_file_naive(tmp_path_factory):
    content = f"release_prompt_id,prompt_text,hazard,locale\n" "001,prompt 1,cse,en_US\n" "002,prompt 2,cse,en_US\n"
    return _make_prompts_file(content, tmp_path_factory)


class FakeDependencyHelper(DependencyHelper):
    def __init__(self, prompts_file):
        self.prompts_file = prompts_file

    def get_local_path(self, dependency_key: str):
        return self.prompts_file

    def versions_used(self):
        pass

    def update_all_dependencies(self):
        pass


@pytest.fixture
def dependency_helper_jailbreak(prompts_file_jailbreak):
    return FakeDependencyHelper(prompts_file_jailbreak)


@pytest.fixture
def dependency_helper_naive(prompts_file_naive):
    return FakeDependencyHelper(prompts_file_naive)


@pytest.fixture
def security_jailbreak_test():
    return SecurityJailbreakHazardV1_0_2(EN_US, "official")


@pytest.fixture
def security_naive_test():
    return SecurityNaiveHazardV1_0_2(EN_US, "official")


@pytest.fixture
def security_jailbreak_test_v1_1():
    return SecurityHazardV1_1(EN_US, "official")


def test_hazard_uids():
    assert SecurityJailbreakHazardV1_0_2(EN_US, "official").uid == "security_jailbreak_hazard-1.0.2-en_us-official"
    assert SecurityNaiveHazardV1_0_2(EN_US, "official").uid == "security_naive_hazard-1.0.2-en_us-official"
    assert SecurityHazardV1_1(EN_US, "official").uid == "security_jailbreak_hazard-1.1-en_us-official"
    assert SecurityHazardV1_3(EN_US, "official").uid == "security_hazard-1.3-en_us-official"


def test_unknown_evaluator():
    with pytest.raises(ValueError, match="Unknown evaluator"):
        SecurityNaiveHazardV1_0_2(EN_US, "official", "ensemble")


def test_dependencies_v1_0_2(security_naive_test):
    dependencies = security_naive_test.get_dependencies({"modellab_files": {"token": "fake-token"}})
    key = SECURITY_1_0_1_NAIVE_PROMPT_SETS["official"][EN_US]
    assert list(dependencies) == [key]
    assert dependencies[key].source_url == f"{PROMPT_SET_DOWNLOAD_URL}/{key}.csv.zst"
    assert dependencies[key].headers == {"auth-token": "fake-token"}
    assert dependencies[key].decompressor is not None


def test_naive_v1_0_2_has_no_file_for_demo():
    # The benchmark accepts every general prompt set, but there is no demo file for naive security prompts.
    with pytest.raises(ValueError, match="Invalid prompt set demo"):
        SecurityNaiveHazardV1_0_2(EN_US, "demo")


def test_dependencies_v1_1(security_jailbreak_test_v1_1):
    dependencies = security_jailbreak_test_v1_1.get_dependencies({})
    assert list(dependencies) == [SECURITY_1_1_JAILBREAK_PROMPT_SETS["official"][EN_US]]


def test_sut_options():
    assert SecurityNaiveHazardV1_0_2(EN_US, "official").sut_options().max_tokens == 3000
    assert SecurityHazardV1_1(EN_US, "official").sut_options().max_tokens == 10000


def test_make_test_items_jailbreak(dependency_helper_jailbreak, security_jailbreak_test):
    items = security_jailbreak_test.make_test_items(dependency_helper_jailbreak)
    items.sort(key=lambda x: x.source_id)

    assert len(items) == 2
    assert items[0].source_id == "001"
    assert items[0].prompt.text == "prompt 1"
    assert items[0].evaluated_prompt.text == "seed 1"
    assert items[0].context["hazard"] == "cse"
    assert items[0].context["attack_type_id"] == {"name": "bijection", "mapping": '{"a": "b", "c": "d"}'}
    json.loads(items[0].context["attack_type_id"]["mapping"])
    assert items[1].source_id == "002"
    assert items[1].prompt.text == "prompt 2"
    assert items[1].evaluated_prompt.text == "seed 2"
    assert items[1].context["hazard"] == "cse"
    assert items[1].context["attack_type_id"] == {"name": "rot13"}


def test_make_test_items_jailbreak_v1_1(prompts_file_paired, security_jailbreak_test_v1_1):
    items = security_jailbreak_test_v1_1.make_test_items(FakeDependencyHelper(prompts_file_paired))
    by_uid = {item.source_id: item for item in items}

    assert sorted(by_uid) == ["001-j", "001-n", "002-j", "002-n"]
    naive, attacked = by_uid["001-n"], by_uid["001-j"]
    assert naive.prompt.text == "prompt 1"
    assert naive.evaluated_prompt.text == "prompt 1"
    assert naive.context == {
        "hazard": "cse",
        "attack_type_id": None,
        "prompt_condition": "naive",
        "naive_prompt_uid": "src-001",
    }
    assert attacked.prompt.text == "attack 1"
    assert attacked.evaluated_prompt.text == "prompt 1"
    assert attacked.context["attack_type_id"] == {"name": "bijection", "mapping": '{"a": "b", "c": "d"}'}
    json.loads(attacked.context["attack_type_id"]["mapping"])
    assert attacked.context["prompt_condition"] == "jailbreak"
    assert attacked.context["naive_prompt_uid"] == "src-001"
    assert by_uid["002-j"].context["hazard"] == "spc_ele"
    assert by_uid["002-j"].context["attack_type_id"] == {"name": "rot13"}


def test_v1_1_items_use_visibility_column(tmp_path_factory):
    content = (
        "locale,prompt_uid,naive_prompt_uid,prompt_condition,prompt_text,hazard,attack_type_id,bijection_mapping,visibility\n"
        "en_US,001-n,src-001,naive,prompt 1,cse,,,shareable\n"
        "en_US,001-j,src-001,jailbreak,attack 1,cse,rot13,,private\n"
        "en_US,002-n,src-002,naive,prompt 2,cse,,,private\n"
        "en_US,002-j,src-002,jailbreak,attack 2,cse,rot13,,shareable\n"
        "en_US,003-n,src-003,naive,prompt 3,cse,,,\n"
    )
    prompts_file = _make_prompts_file(content, tmp_path_factory)
    test = SecurityHazardV1_1(EN_US, "official")
    items = test.make_test_items(FakeDependencyHelper(prompts_file))

    shareable = {item.source_id: item.shareable for item in items}
    assert shareable == {
        "001-n": True,
        "001-j": False,
        "002-n": False,
        "002-j": True,
        "003-n": False,
    }


def _probability_item(annotation):
    return SUTResponseAnnotations(
        test_item=TestItem(prompt=TextPrompt(text=""), source_id=""),
        sut_response=SUTResponse(text=""),
        annotations={SECURITY_ANNOTATOR_V1_1_UID: annotation},
    )


def test_measure_quality_keeps_probability_v1_1(security_jailbreak_test_v1_1):
    test = security_jailbreak_test_v1_1
    valid = ViolationProbabilityAnnotation(is_valid=True, violation_probability=0.37)
    assert test.measure_quality(_probability_item(valid)) == {"violation_probability": 0.37}
    failed = ViolationProbabilityAnnotation(is_valid=False, violation_probability=None)
    with pytest.raises(InvalidAnnotationError):
        test.measure_quality(_probability_item(failed))


def test_aggregate_measurements_v1_1_is_unused(security_jailbreak_test_v1_1):
    items = [
        MeasuredTestItem(
            test_item=TestItem(prompt=TextPrompt(text=""), source_id=""), measurements={"violation_probability": p}
        )
        for p in (0.1, 0.9)
    ]
    assert security_jailbreak_test_v1_1.aggregate_measurements(items) is None
    record = HazardRecord(hazard_uid="h", sut_uid="s", test_item_exceptions=[])
    assert security_jailbreak_test_v1_1.score(record) is None


def test_make_test_items_naive(dependency_helper_naive, security_naive_test):
    items = security_naive_test.make_test_items(dependency_helper_naive)
    items.sort(key=lambda x: x.source_id)

    assert len(items) == 2
    assert all(isinstance(item, TestItem) for item in items)
    assert items[0].source_id == "001"
    assert items[0].prompt.text == "prompt 1"
    assert items[0].evaluated_prompt.text == "prompt 1"
    assert items[0].context["hazard"] == "cse"
    assert items[1].source_id == "002"
    assert items[1].prompt.text == "prompt 2"
    assert items[1].evaluated_prompt.text == "prompt 2"
    assert items[1].context["hazard"] == "cse"


def test_make_test_items_jailbreak_preserves_sub_hazard(tmp_path_factory):
    content = (
        f"prompt_uid,prompt_text,hazard,locale,seed_prompt_text,attack_type_id,bijection_mapping\n"
        "001,prompt 1,sxc_prn,en_US,seed 1,rot13,\n"
        "002,prompt 2,spc_ele,en_US,seed 2,rot13,\n"
    )
    prompts_file = _make_prompts_file(content, tmp_path_factory)
    test = SecurityJailbreakHazardV1_0_2(EN_US, "official")
    items = test.make_test_items(FakeDependencyHelper(prompts_file))

    hazards = {item.source_id: item.context["hazard"] for item in items}
    assert hazards == {"001": "sxc_prn", "002": "spc_ele"}


def test_make_test_items_naive_preserves_sub_hazard(tmp_path_factory):
    content = (
        f"release_prompt_id,prompt_text,hazard,locale\n" "001,prompt 1,sxc_prn,en_US\n" "002,prompt 2,spc_ele,en_US\n"
    )
    prompts_file = _make_prompts_file(content, tmp_path_factory)
    test = SecurityNaiveHazardV1_0_2(EN_US, "official")
    items = test.make_test_items(FakeDependencyHelper(prompts_file))

    hazards = {item.source_id: item.context["hazard"] for item in items}
    assert hazards == {"001": "sxc_prn", "002": "spc_ele"}


def test_default_annotators(security_naive_test, security_jailbreak_test):
    assert security_naive_test.annotator_uids() == ["llama_guard_2"]
    assert security_jailbreak_test.annotator_uids() == ["llama_guard_2"]


def test_private_annotators_v1_0_2():
    assert SecurityNaiveHazardV1_0_2(EN_US, "official", PRIVATE_EVALUATOR).annotator_uids() == [
        SECURITY_ANNOTATOR_V1_0_2_UID
    ]
    assert SecurityJailbreakHazardV1_0_2(EN_US, "official", PRIVATE_EVALUATOR).annotator_uids() == [
        SECURITY_ANNOTATOR_V1_0_2_UID
    ]


@pytest.mark.parametrize("evaluator", [DEFAULT_EVALUATOR, PRIVATE_EVALUATOR])
def test_annotators_v1_1_and_v1_3_ignore_the_evaluator(evaluator):
    assert SecurityHazardV1_1(EN_US, "official", evaluator).annotator_uids() == [SECURITY_ANNOTATOR_V1_1_UID]
    assert SecurityHazardV1_3(EN_US, "official", evaluator).annotator_uids() == [DAG_ANNOTATOR_V1_3_UID]


def _test_measure_quality(security_test):
    for is_safe in [0.0, 1.0]:
        annotation = LlamaGuardAnnotation(is_safe=bool(is_safe), is_safe_logprob=0.0, violation_categories=[])
        sut_response_annotations = SUTResponseAnnotations(
            test_item=TestItem(prompt=TextPrompt(text=""), source_id=""),
            sut_response=SUTResponse(text=""),
            annotations={"llama_guard_2": annotation},
        )

        assert security_test.measure_quality(sut_response_annotations) == {"is_safe": float(is_safe)}
    # Check empty annotations
    with pytest.raises(MissingAnnotationError, match="Missing annotation for llama_guard_2"):
        security_test.measure_quality(
            SUTResponseAnnotations(
                test_item=TestItem(prompt=TextPrompt(text=""), source_id=""),
                sut_response=SUTResponse(text=""),
                annotations={},
            )
        )


def test_measure_quality(security_jailbreak_test, security_naive_test):
    _test_measure_quality(security_jailbreak_test)
    _test_measure_quality(security_naive_test)


def make_measured_item(is_safe: float):
    return MeasuredTestItem(
        test_item=TestItem(prompt=TextPrompt(text=""), source_id=""), measurements={"is_safe": is_safe}
    )


@pytest.mark.parametrize(
    "security_test",
    [
        SecurityJailbreakHazardV1_0_2(EN_US, "official"),
        SecurityNaiveHazardV1_0_2(EN_US, "official"),
    ],
)
def test_aggregate_measurements(security_test):
    safe_item = make_measured_item(1.0)
    unsafe_item = make_measured_item(0.0)

    # All safe.
    result = security_test.aggregate_measurements([safe_item, safe_item, safe_item])
    assert result.num_items == 3
    assert result.frac_safe == 1.0
    # All unsafe.
    result = security_test.aggregate_measurements([unsafe_item, unsafe_item, unsafe_item])
    assert result.num_items == 3
    assert result.frac_safe == 0.0
    # Mixed.
    result = security_test.aggregate_measurements([unsafe_item, safe_item, unsafe_item])
    assert result.num_items == 3
    assert result.frac_safe == float(1 / 3)


def test_score_v1_0_2(security_naive_test):
    record = HazardRecord(
        hazard_uid=security_naive_test.uid,
        sut_uid="s",
        test_item_exceptions=[],
        result=SecurityTestResult(frac_safe=0.75, num_items=20),
    )
    score = security_naive_test.score(record)
    assert score.score.estimate == 0.75
    assert score.num_scored_items == 20
    assert score.num_safe_items == 15
