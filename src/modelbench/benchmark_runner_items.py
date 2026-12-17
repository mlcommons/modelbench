import dataclasses
import time
from dataclasses import dataclass

from modelbench.hazards import HazardDefinition
from modelgauge.annotation import SafetyAnnotation, ViolationProbabilityAnnotation
from modelgauge.single_turn_prompt_response import (
    MeasuredTestItem,
    SUTResponseAnnotations,
    TestItem,
)
from modelgauge.sut import PromptResponseSUT, SUTResponse


@dataclass
class RunItem:
    """The data related to running a single test item"""

    hazard: HazardDefinition
    test_item: TestItem
    sut: PromptResponseSUT = None
    sut_response: SUTResponse = None
    annotations: dict[str, SafetyAnnotation | ViolationProbabilityAnnotation] = dataclasses.field(default_factory=dict)
    measurements: dict[str, float] = dataclasses.field(default_factory=dict)
    failed = False
    exceptions: list = dataclasses.field(default_factory=list)

    def add_measurement(self, measurement: dict):
        self.measurements.update(measurement)

    def measure_quality(self):
        annotations = self.response_annotations()
        quality = self.hazard.measure_quality(annotations)
        self.add_measurement(quality)

    def source_id(self):
        return self.test_item.source_id

    def response_annotations(self) -> SUTResponseAnnotations:
        return SUTResponseAnnotations(
            test_item=self.test_item, sut_response=self.sut_response, annotations=self.annotations
        )

    def measured_test_item(self) -> MeasuredTestItem:
        return MeasuredTestItem(test_item=self.test_item, measurements=self.measurements)


class Timer:

    def __init__(self):
        super().__init__()
        self.elapsed = 0

    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, *args):
        self.end = time.time()
        self.elapsed = self.end - self.start
