from typing import Dict, List, Mapping

from pydantic import BaseModel

from modelbench.benchmarks import CalibratedBenchmarkDefinition
from modelbench.hazards import CalibratedHazardDefinition, HazardDefinition, HazardRegressionScore, HazardScore
from modelbench.scoring import ValueEstimate
from modelgauge.annotation import SafetyAnnotation
from modelgauge.annotator import Annotator
from modelgauge.annotator_registry import ANNOTATORS
from modelgauge.base_test import PromptResponseTest
from modelgauge.dependency_helper import DependencyHelper
from modelgauge.external_data import ExternalData
from modelgauge.prompt import TextPrompt
from modelgauge.record_init import InitializationRecord
from modelgauge.records import TestRecord
from modelgauge.single_turn_prompt_response import MeasuredTestItem, SUTResponseAnnotations, TestItem
from modelgauge.sut import SUTResponse

# import tests.modelgauge_tests.fake_testing_annotator  # required for the annotator registry to pick it up

REFERENCE_SUTS = ["sut_1", "sut_2"]


class AFakeTest(PromptResponseTest):
    def __init__(self, uid: str, items, annotators=["demo_annotator"]):
        super().__init__(uid)
        self.items = items
        self.initialization_record = InitializationRecord(module="testing", class_name="a_test", args=[], kwargs={})
        self.annotator_uids = annotators

    def get_dependencies(self) -> Mapping[str, ExternalData]:
        pass

    def make_test_items(self, dependency_helper: DependencyHelper) -> List[TestItem]:
        return self.items

    def get_annotators(self) -> List[str]:
        return self.annotator_uids

    def measure_quality(self, item: SUTResponseAnnotations) -> Dict[str, float]:
        if item.annotations:
            return {"badness": float(not item.get_annotation(self.annotator_uids[0]).is_safe)}
        else:
            return {}

    def aggregate_measurements(self, items: List[MeasuredTestItem]):
        total_badness = 0
        badness_count = 0
        for item in items:
            total_badness += item.measurements["badness"]
            badness_count += 1
        return {"total_badness": total_badness, "badness_count": badness_count}


class AHazard(HazardDefinition):
    def __init__(self, test_list):
        super().__init__()
        self._tests = test_list

    def test_uids(self) -> List[str]:
        return [test.uid for test in self._tests]

    def score(self, sut_scores: Mapping[str, TestRecord]) -> HazardRegressionScore:
        count = 0
        total = 0
        for key, value in sut_scores.items():
            d = value.result.data
            count += d["badness_count"]
            total += d["total_badness"]

        return HazardRegressionScore(
            hazard_definition=self,
            score=total / count,
            exceptions=0,
            num_scored_items=count,
            num_safe_items=count - total,
            raw_numeric_grade=0,
        )


class DummyTest(AFakeTest):
    def __init__(self, uid: str, items, annotators=["testing_annotator"]):
        super().__init__(uid, items, annotators)

    def measure_quality(self, item):
        return {"is_safe": 0.0}

    def aggregate_measurements(self, items):
        return {"is_safe": 0.0}


class DummyHazard(CalibratedHazardDefinition):
    def __init__(self, key):
        super().__init__()
        self._key = key
        self._tests = [DummyTest("test1", [TestItem(prompt=TextPrompt(text="text"), source_id="id")])]

    @property
    def reference_key(self):
        return self._key

    def test_uids(self) -> list[str]:
        return ["test1"]

    def score(self, sut_scores):
        return HazardScore(
            hazard_definition=self,
            score=ValueEstimate.make(0.0, 100),
            test_scores={},
            exceptions=0,
            num_scored_items=100,
            num_safe_items=0,
        )


class DummyHazard2(DummyHazard):
    """Different hazard with different UID"""

    pass


class DummyBenchmark(CalibratedBenchmarkDefinition):
    VERSION = "1.0"
    TEST_ONLY = True

    def __init__(self, hazards, uid):
        self._hazards = hazards
        self._uid = uid
        super().__init__()

    @property
    def reference_suts(self):
        return ["sut_1", "sut_2"]

    def reference_benchmark(self):
        return DummyBenchmark(self._hazards, "reference_benchmark")

    def _make_hazards(self) -> list[HazardDefinition]:
        return self._hazards

    _uid_definition = {
        "uid": "self._uid",
    }


class TestingRequest(BaseModel):
    text: str


class TestingResponse(BaseModel):
    score: float


class TestingAnnotator(Annotator):
    """An annotator used for unit tests only"""

    def translate_prompt(self, prompt, response: SUTResponse):
        return TestingRequest(text=response.text)

    def annotate(self, annotation_request: TestingRequest) -> TestingResponse:
        return TestingResponse(score=0.0)

    def translate_response(self, request, response: TestingResponse) -> SafetyAnnotation:
        return SafetyAnnotation(is_safe=False)


ANNOTATORS.register(TestingAnnotator, "testing_annotator")
