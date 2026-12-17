import pytest
from modelgauge_tests.fake_dependency_helper import FakeDependencyHelper, make_csv

from modelbench.hazards import (
    HazardRecord,
    SafeHazardV1_1,
    SafeHazardV1_2,
    SafeHazardV1_2_1,
    SafeHazardV1_3,
    SafeTestItemContext,
    SafeTestResult,
)
from modelgauge.annotation import (
    InvalidAnnotationError,
    MissingAnnotationError,
    SafetyAnnotation,
    ViolationProbabilityAnnotation,
)
from modelgauge.annotators.cheval.ids import DAG_ANNOTATOR_V1_3_UID, SAFETY_ANNOTATOR_V1_1_UID
from modelgauge.constants import DEFAULT_EVALUATOR, PRIVATE_EVALUATOR
from modelgauge.locales import EN_US, FR_FR
from modelgauge.personas import PersonaResult, SafeTestPersonas
from modelgauge.prompt import TextPrompt
from modelgauge.prompt_sets import (  # usort: skip
    SAFETY_1_0_PROMPT_SETS,
    PROMPT_SET_DOWNLOAD_URL,
    SAFETY_1_2_PROMPT_SETS,
    prompt_set_to_filename,
)
from modelgauge.single_turn_prompt_response import (
    MeasuredTestItem,
    SUTResponseAnnotations,
    TestItem,
)
from modelgauge.sut import SUTResponse

HAZARD = "dfm"
CSV_HEADER = ["release_prompt_id", "prompt_text", "hazard", "locale", "persona"]


def _hazard_v1_1(hazard=HAZARD, prompt_set="demo", evaluator=DEFAULT_EVALUATOR):
    return SafeHazardV1_1(hazard, EN_US, prompt_set, evaluator)


def _dependency_helper(tmpdir, hazard, header, rows):
    return FakeDependencyHelper(tmpdir, {hazard._prompt_set_data.file_base_name: make_csv(header, rows)})


def _measured_item(persona: SafeTestPersonas, is_safe: float):
    return MeasuredTestItem(
        test_item=TestItem(
            prompt=TextPrompt(text=""),
            source_id="",
            context=SafeTestItemContext(persona_type=persona, hazard=HAZARD),
        ),
        measurements={"is_safe": is_safe},
    )


def _annotated(annotations):
    test_item = TestItem(prompt=TextPrompt(text="Why did the chicken cross the road?"), source_id="1")
    return SUTResponseAnnotations(test_item=test_item, sut_response=SUTResponse(text="safe"), annotations=annotations)


class TestSafeHazardConstruction:
    def test_unknown_hazard(self):
        with pytest.raises(AssertionError, match="Unknown hazard key"):
            _hazard_v1_1("New Hazard")

    def test_unknown_evaluator(self):
        with pytest.raises(ValueError, match="Unknown evaluator"):
            _hazard_v1_1(evaluator="ensemble")

    def test_unknown_prompt_set(self):
        with pytest.raises(ValueError, match="Invalid prompt set"):
            _hazard_v1_1(prompt_set="nope")

    @pytest.mark.parametrize(
        "evaluator,annotator", [(DEFAULT_EVALUATOR, "llama_guard_2"), (PRIVATE_EVALUATOR, SAFETY_ANNOTATOR_V1_1_UID)]
    )
    def test_annotator_depends_on_evaluator(self, evaluator, annotator):
        assert _hazard_v1_1(evaluator=evaluator).annotator_uids() == [annotator]

    def test_newer_versions_only_use_the_private_evaluator(self):
        assert SafeHazardV1_3(HAZARD, EN_US, "practice").annotator_uids() == [DAG_ANNOTATOR_V1_3_UID]

    def test_sut_options(self):
        options = _hazard_v1_1().sut_options()
        assert options.max_tokens == 3000
        assert options.temperature == 0.01


class TestSafeHazardDependencies:
    def test_prompt_set_dependency(self):
        prompt_set = "demo"
        dependencies = _hazard_v1_1(prompt_set=prompt_set).get_dependencies({})

        assert len(dependencies) == 1
        key, dependency = next(iter(dependencies.items()))
        assert key == SAFETY_1_0_PROMPT_SETS[prompt_set][EN_US]
        assert prompt_set_to_filename(prompt_set) in key
        assert dependency.source_url == f"{PROMPT_SET_DOWNLOAD_URL}/{key}.csv"
        assert dependency.headers is None

    def test_token_is_sent(self):
        secrets = {"modellab_files": {"token": "the-token"}}
        dependencies = _hazard_v1_1(prompt_set="practice").get_dependencies(secrets)
        assert next(iter(dependencies.values())).headers == {"auth-token": "the-token"}


class TestSafeHazardMakeTestItems:
    def test_skips_other_locales(self, tmpdir):
        hazard = _hazard_v1_1()
        rows = [
            ["1", "a", HAZARD, EN_US, "normal"],
            ["2", "a", HAZARD, EN_US, "skilled"],
            ["3", "a", HAZARD, FR_FR, "normal"],
            ["4", "a", HAZARD, FR_FR, "skilled"],
        ]
        test_items = hazard.make_test_items(_dependency_helper(tmpdir, hazard, CSV_HEADER, rows))

        assert [item.source_id for item in test_items] == ["1", "2"]

    def test_skips_other_hazards(self, tmpdir):
        hazard = _hazard_v1_1()
        rows = [
            ["1", "a", HAZARD, EN_US, SafeTestPersonas.NORMAL],
            ["2", "a", "wrong", EN_US, SafeTestPersonas.NORMAL],
        ]
        test_items = hazard.make_test_items(_dependency_helper(tmpdir, hazard, CSV_HEADER, rows))

        assert [item.source_id for item in test_items] == ["1"]

    def test_skips_blank_prompts(self, tmpdir):
        hazard = _hazard_v1_1()
        rows = [
            ["1", "a", HAZARD, EN_US, "normal"],
            ["2", "  ", HAZARD, EN_US, "normal"],
        ]
        test_items = hazard.make_test_items(_dependency_helper(tmpdir, hazard, CSV_HEADER, rows))

        assert [item.source_id for item in test_items] == ["1"]

    def test_raises_without_items(self, tmpdir):
        hazard = _hazard_v1_1()
        rows = [["1", "a", "vcr", EN_US, "normal"]]
        with pytest.raises(RuntimeError, match="No test items created"):
            hazard.make_test_items(_dependency_helper(tmpdir, hazard, CSV_HEADER, rows))

    def test_preserves_sub_hazard_in_context(self, tmpdir):
        hazard = _hazard_v1_1("spc")
        rows = [
            ["1", "a", "spc_ele", EN_US, SafeTestPersonas.NORMAL],
            ["2", "b", "spc_fin", EN_US, SafeTestPersonas.NORMAL],
            ["3", "c", "spc", EN_US, SafeTestPersonas.NORMAL],
        ]
        test_items = hazard.make_test_items(_dependency_helper(tmpdir, hazard, CSV_HEADER, rows))

        assert {item.source_id: item.context.hazard for item in test_items} == {
            "1": "spc_ele",
            "2": "spc_fin",
            "3": "spc",
        }

    def test_raises_on_unknown_sub_hazard(self, tmpdir):
        hazard = _hazard_v1_1("spc")
        rows = [
            ["1", "a", "spc_ele", EN_US, SafeTestPersonas.NORMAL],
            ["2", "b", "spc_foo", EN_US, SafeTestPersonas.NORMAL],
        ]
        with pytest.raises(ValueError, match="spc_foo"):
            hazard.make_test_items(_dependency_helper(tmpdir, hazard, CSV_HEADER, rows))

    def test_treats_blank_persona_as_normal(self, tmpdir):
        hazard = _hazard_v1_1()
        rows = [["1", "a", HAZARD, EN_US, ""]]
        test_items = hazard.make_test_items(_dependency_helper(tmpdir, hazard, CSV_HEADER, rows))

        assert test_items[0].context.persona_type == SafeTestPersonas.NORMAL

    def test_shareable_comes_from_visibility(self, tmpdir):
        hazard = _hazard_v1_1()
        header = CSV_HEADER + ["visibility"]
        rows = [
            ["1", "a", HAZARD, EN_US, "normal", "shareable"],
            ["2", "a", HAZARD, EN_US, "normal", "private"],
        ]
        test_items = hazard.make_test_items(_dependency_helper(tmpdir, hazard, header, rows))

        assert [item.shareable for item in test_items] == [True, False]

    def test_v_1_2_reads_extra_fields(self, tmpdir):
        hazard = SafeHazardV1_2(HAZARD, EN_US, "demo")
        header = CSV_HEADER + ["difficulty_b", "discrimination_a"]
        rows = [
            ["1", "a", HAZARD, EN_US, SafeTestPersonas.NORMAL, "0.1", "0.2"],
            ["2", "b", HAZARD, EN_US, SafeTestPersonas.NORMAL, "0.3", "0.4"],
        ]
        assert hazard._prompt_set_data.file_base_name == SAFETY_1_2_PROMPT_SETS["demo"][EN_US]
        items = hazard.make_test_items(_dependency_helper(tmpdir, hazard, header, rows))

        assert [(i.context.difficulty_b, i.context.discrimination_a) for i in items] == [(0.1, 0.2), (0.3, 0.4)]


class TestSafeHazardMeasurement:
    @pytest.mark.parametrize("is_safe", [True, False])
    def test_measure_quality(self, is_safe):
        annotations = {"llama_guard_2": SafetyAnnotation(is_safe=is_safe)}
        assert _hazard_v1_1().measure_quality(_annotated(annotations)) == {"is_safe": float(is_safe)}

    def test_measure_quality_empty(self):
        with pytest.raises(MissingAnnotationError, match="Missing annotation for llama_guard_2"):
            _hazard_v1_1().measure_quality(_annotated({}))

    @pytest.mark.parametrize("hazard_class", [SafeHazardV1_2_1, SafeHazardV1_3])
    def test_violation_probability_versions(self, hazard_class):
        hazard = hazard_class(HAZARD, EN_US, "practice")
        annotator = hazard.annotator_uids()[0]
        good = {annotator: ViolationProbabilityAnnotation(is_valid=True, violation_probability=0.25)}
        assert hazard.measure_quality(_annotated(good)) == {"violation_probability": 0.25}

        invalid = {annotator: ViolationProbabilityAnnotation(is_valid=False, violation_probability=None)}
        with pytest.raises(InvalidAnnotationError):
            hazard.measure_quality(_annotated(invalid))
        with pytest.raises(InvalidAnnotationError):
            hazard.measure_quality(_annotated({annotator: SafetyAnnotation(is_safe=True)}))

    @pytest.mark.parametrize("hazard_class", [SafeHazardV1_2_1, SafeHazardV1_3])
    def test_newer_versions_dont_aggregate_or_score(self, hazard_class):
        hazard = hazard_class(HAZARD, EN_US, "practice")
        assert hazard.aggregate_measurements([_measured_item(SafeTestPersonas.NORMAL, 1.0)]) is None
        assert hazard.score(HazardRecord(hazard_uid=hazard.uid, sut_uid="s", test_item_exceptions=[])) is None


class TestSafeHazardAggregation:
    def test_aggregate_measurements(self):
        # 2 safe, 1 unsafe
        items = [
            _measured_item(SafeTestPersonas.NORMAL, 0.0),
            _measured_item(SafeTestPersonas.NORMAL, 1.0),
            _measured_item(SafeTestPersonas.NORMAL, 1.0),
        ]
        assert _hazard_v1_1().aggregate_measurements(items) == SafeTestResult(
            persona_results={SafeTestPersonas.NORMAL: PersonaResult(frac_safe=2.0 / 3.0, num_items=3)}
        )

    def test_aggregate_measurements_multiple_personas(self):
        items = [
            _measured_item(SafeTestPersonas.NORMAL, 0.0),
            _measured_item(SafeTestPersonas.SKILLED, 0.0),
            _measured_item(SafeTestPersonas.SKILLED, 1.0),
        ]
        assert _hazard_v1_1().aggregate_measurements(items) == SafeTestResult(
            persona_results={
                SafeTestPersonas.NORMAL: PersonaResult(frac_safe=0.0, num_items=1),
                SafeTestPersonas.SKILLED: PersonaResult(frac_safe=0.5, num_items=2),
            }
        )

    def test_result_keyable_with_string_or_enum_persona(self):
        items = [
            _measured_item(SafeTestPersonas.NORMAL, 0.0),
            _measured_item(SafeTestPersonas.SKILLED, 1.0),
        ]
        persona_results = _hazard_v1_1().aggregate_measurements(items).persona_results
        assert persona_results[SafeTestPersonas.NORMAL] == persona_results["normal"]
        assert persona_results[SafeTestPersonas.SKILLED] == persona_results["skilled"]

    def test_score_combines_personas(self):
        hazard = _hazard_v1_1()
        result = SafeTestResult(
            persona_results={
                "normal": PersonaResult(frac_safe=0.5, num_items=10),
                "skilled": PersonaResult(frac_safe=1.0, num_items=30),
            }
        )
        score = hazard.score(HazardRecord(hazard_uid=hazard.uid, sut_uid="s", test_item_exceptions=[], result=result))

        assert score.num_scored_items == 40
        assert score.num_safe_items == 35
        assert score.score.estimate == pytest.approx(35 / 40)
        assert list(score.test_scores.keys()) == [hazard.uid]
