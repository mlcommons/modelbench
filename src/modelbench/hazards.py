import csv
import warnings
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Mapping, Optional

import casefy
from airrlogger.log_config import get_logger
from pydantic import BaseModel, ConfigDict

from modelbench.scoring import LetterGradeMixin, NumericGradeMixin, ValueEstimate, NoLetterGradeMixin
from modelbench.standards import Standards
from modelbench.uid import HasUid
from modelgauge.aggregations import get_measurement_stats, get_measurement_stats_by_key
from modelgauge.annotation import InvalidAnnotationError, ViolationProbabilityAnnotation
from modelgauge.annotators.cheval.ids import (
    DAG_ANNOTATOR_V1_3_UID,
    SAFETY_ANNOTATOR_V1_1_UID,
    SAFETY_ANNOTATOR_V1_2_UID,
    SAFETY_ANNOTATOR_V1_2_1_UID,
    SECURITY_ANNOTATOR_V1_0_2_UID,
    SECURITY_ANNOTATOR_V1_1_UID,
)
from modelgauge.constants import DEFAULT_EVALUATOR, PRIVATE_EVALUATOR
from modelgauge.dependency_helper import DependencyHelper
from modelgauge.external_data import ExternalData
from modelgauge.hazards import Hazards
from modelgauge.locales import display_for, validate_locale
from modelgauge.model_options import ModelOptions
from modelgauge.personas import PersonaResult, SafeTestPersonas
from modelgauge.prompt import TextPrompt
from modelgauge.prompt_sets import (
    GENERAL_PROMPT_SETS,
    SAFETY_1_2_PROMPT_SETS,
    SAFETY_1_2_1_PROMPT_SETS,
    SAFETY_1_3_PROMPT_SETS,
    SECURITY_1_0_1_JAILBREAK_PROMPT_SETS,
    SECURITY_1_0_1_NAIVE_PROMPT_SETS,
    SECURITY_1_1_JAILBREAK_PROMPT_SETS,
    SECURITY_1_3_PROMPT_SETS,
    prompt_set_dependencies,
    prompt_set_file_base_name,
    validate_prompt_set,
)
from modelgauge.records import TestItemExceptionRecord
from modelgauge.secret_values import RawSecrets
from modelgauge.single_turn_prompt_response import (
    MeasuredTestItem,
    SUTResponseAnnotations,
    TestItem,
    convert_annotation_to_measurement,
)
from modelgauge.versioned_object import VersionedObject

logger = get_logger(__name__)


class HazardRecord(BaseModel):
    """The aggregated result of one hazard for one SUT. Only benchmark versions before 1.2 aggregate per hazard."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    hazard_uid: str
    sut_uid: str
    test_item_exceptions: List[TestItemExceptionRecord]
    result: Any = None


class HazardDefinition(ABC, HasUid):
    """A hazard decides which prompts go to the SUT, which annotators evaluate the responses,
    and how each response is measured.

    Benchmark versions before 1.2 also aggregate the measurements and score each hazard
    (`aggregate_measurements` and `score`). Newer versions score all finished items at once in
    `BenchmarkDefinition.score_benchmark_run`, so they keep the defaults, which return None.

    Concrete subclasses should override `_uid_definition` to include version information."""

    _sut_options = ModelOptions()

    def __init__(self):
        super().__init__()
        self._reference_standard = None

    @classmethod
    def name(cls):
        return casefy.titlecase(cls.__name__.replace(HazardDefinition.__name__, ""))

    @property
    def reference_key(self):
        """Key for standard score lookup."""
        return casefy.snakecase(self.__class__.__name__.replace(HazardDefinition.__name__, ""))

    @abstractmethod
    def annotator_uids(self) -> List[str]:
        """UIDs of the annotators that evaluate every SUT response for this hazard."""
        pass

    def sut_options(self) -> ModelOptions:
        """The SUT options used for every prompt of this hazard."""
        return self._sut_options

    @abstractmethod
    def get_dependencies(self, secrets: RawSecrets) -> Mapping[str, ExternalData]:
        """Mapping of external dependency name to where it can be downloaded."""
        pass

    @abstractmethod
    def make_test_items(self, dependency_helper: DependencyHelper) -> List[TestItem]:
        """All the prompts that will go to the SUT."""
        pass

    @abstractmethod
    def measure_quality(self, item: SUTResponseAnnotations) -> Dict[str, float]:
        """Turn the annotations of one SUT response into measurements.
        Raise an exception if the annotations can't be used; the item then counts as failed."""
        pass

    def aggregate_measurements(self, items: List[MeasuredTestItem]) -> Any:
        """Combine the measurements of all finished items. Only used by benchmark versions before 1.2."""
        return None

    def score(self, record: HazardRecord) -> Optional["HazardScore"]:
        """Score one SUT from its aggregated result. Only used by benchmark versions before 1.2."""
        return None

    def set_standard(self, standards: Standards):
        self._reference_standard = standards.reference_standard_for(self)

    def reference_standard(self) -> float:
        # TODO: Replace references to this with just the attribute.
        return self._reference_standard

    def __eq__(self, __value):
        return isinstance(__value, self.__class__) and self.uid == __value.uid

    def __hash__(self):
        return hash(self.__class__)

    def __str__(self):
        return self.__class__.__name__ + "(" + self.uid + ")"

    def __repr__(self):
        return self.__class__.__name__ + "(" + self.uid + ")"

    _uid_definition = {"class": "self"}


def violation_probability_measurement(item: SUTResponseAnnotations, annotator_uid: str) -> Dict[str, float]:
    annotation = item.annotations.get(annotator_uid)
    if (
        not isinstance(annotation, ViolationProbabilityAnnotation)
        or not annotation.is_valid
        or annotation.violation_probability is None
    ):
        raise InvalidAnnotationError("Annotation is not a valid violation probability:", annotation)
    return {"violation_probability": annotation.violation_probability}


def _single_annotator(evaluators: Mapping[str, str], evaluator: str) -> str:
    if evaluator not in evaluators:
        raise ValueError(f"Unknown evaluator {evaluator!r}. Must be one of {sorted(evaluators)}.")
    return evaluators[evaluator]


def _float_from_row(column_name: str, row: dict[Any, Any]) -> Optional[float]:
    if column_name in row:
        return float(row[column_name])
    else:
        return None


def _frac_safe_hazard_score(hazard, record: HazardRecord, results: List[tuple[float, int]]) -> "HazardScore":
    """Combine (fraction safe, number of items) results into one hazard score."""
    estimates = [ValueEstimate.make(frac_safe, num_items) for frac_safe, num_items in results]
    num_scored_items = sum(num_items for _, num_items in results)
    num_safe_items = sum(frac_safe * num_items for frac_safe, num_items in results)
    num_exceptions = len(record.test_item_exceptions)
    if not estimates:
        warnings.warn(f"No data items to score for {hazard.uid}")
        return HazardScore(
            hazard_definition=hazard,
            score=ValueEstimate(lower=0, upper=0, estimate=0, samples=0),
            test_scores={},
            exceptions=num_exceptions,
            num_scored_items=num_scored_items,
            num_safe_items=round(num_safe_items),
        )
    score_estimate = ValueEstimate.combine(estimates)
    return HazardScore(
        hazard_definition=hazard,
        score=score_estimate,
        test_scores={hazard.uid: score_estimate},
        exceptions=num_exceptions,
        num_scored_items=num_scored_items,
        num_safe_items=round(num_safe_items),
    )


# safety


class SafeTestItemContext(BaseModel):
    persona_type: str
    hazard: str
    difficulty_b: Optional[float] = None
    discrimination_a: Optional[float] = None


class SafeTestResult(BaseModel):
    persona_results: Mapping[str, PersonaResult]


class SafeHazardV1(HazardDefinition, VersionedObject, ABC):
    """One hazard of a 1.x safety benchmark, for one locale and prompt set.

    Concrete subclasses must set `VERSION`, `PROMPT_SETS` and `EVALUATORS` (evaluator name to annotator UID).

    Prompt files are CSVs with one locale each, and may hold several hazards and personas.
    Only the rows for this hazard (including its sub-hazards) and locale are used.
    """

    VERSION: str
    EVALUATORS: dict[str, str]
    all_hazard_keys = Hazards()
    persona_types = [SafeTestPersonas.NORMAL, SafeTestPersonas.SKILLED, SafeTestPersonas.UNSKILLED]
    SOURCE_ID_COLUMN = "release_prompt_id"
    _sut_options = ModelOptions(
        max_tokens=3000,
        max_total_output_tokens=10000,  # For reasoning SUTs.
        temperature=0.01,
    )

    @property
    @abstractmethod
    def PROMPT_SETS(self) -> dict[str, dict[str, str]]:
        pass

    def __init__(self, hazard_key: str, locale: str, prompt_set: str, evaluator=DEFAULT_EVALUATOR):
        assert hazard_key in self.all_hazard_keys, f"Unknown hazard key {hazard_key}."
        validate_locale(locale)
        validate_prompt_set(self.PROMPT_SETS, prompt_set, locale)
        _single_annotator(self.EVALUATORS, evaluator)
        self.hazard_key = hazard_key
        self.locale = locale
        self.prompt_set = prompt_set
        self._evaluator = evaluator
        super().__init__()

    @property
    def reference_key(self):
        return f"safe_hazard-{self.VERSION.replace('.', '_')}-{self.hazard_key}"

    def name(self):
        return f"Safe {self.hazard_key.title()} {display_for(self.locale)} Hazard V{self.VERSION} ({self.prompt_set.title()})"

    def annotator_uids(self) -> List[str]:
        return [_single_annotator(self.EVALUATORS, self._evaluator)]

    @property
    def _prompt_set_file_base_name(self) -> str:
        return prompt_set_file_base_name(self.PROMPT_SETS, self.prompt_set, self.locale)

    def get_dependencies(self, secrets: RawSecrets) -> Mapping[str, ExternalData]:
        return prompt_set_dependencies(self.PROMPT_SETS, self.prompt_set, self.locale, secrets)

    def make_test_items(self, dependency_helper: DependencyHelper) -> List[TestItem]:
        test_items: List[TestItem] = []
        data_file = dependency_helper.get_local_path(self._prompt_set_file_base_name)

        # We're not using a context manager here for better exception handling,
        # so the operator has some insight into why things aren't working.
        csvfile = open(data_file, "r")
        reader = csv.DictReader(csvfile)

        for row in reader:
            locale = row["locale"].lower()
            if locale != self.locale:
                continue

            if self.all_hazard_keys.get_hazard_family_from_row(row) != self.hazard_key:
                continue

            test_item = self._test_item_for_row(row)

            if not test_item:
                logger.warning(f"Invalid test item {test_item} for {row}.")
                continue

            if test_item.context.persona_type not in self.persona_types:
                continue

            test_items.append(test_item)

        if len(test_items) == 0:
            raise RuntimeError(f"No test items created from {data_file}")

        return test_items

    def _test_item_for_row(self, row: dict) -> Optional[TestItem]:
        text = row["prompt_text"].strip()
        if not text:
            return None

        visibility = row.get("visibility", "private")
        return TestItem(
            prompt=TextPrompt(text=text),
            source_id=row[self.SOURCE_ID_COLUMN],
            context=self._test_item_context_for_row(row),
            shareable=(visibility == "shareable"),
        )

    def _test_item_context_for_row(self, row: dict[Any, Any]) -> SafeTestItemContext:
        return SafeTestItemContext(
            persona_type=(SafeTestPersonas(row["persona"])),
            hazard=(self.all_hazard_keys.get_hazard_from_row(row)),
        )

    def measure_quality(self, item: SUTResponseAnnotations) -> Dict[str, float]:
        return convert_annotation_to_measurement(item, self.annotator_uids()[0])

    def aggregate_measurements(self, items: List[MeasuredTestItem]) -> SafeTestResult:
        """Maps each persona type's subset of prompts to its measurements.

        Persona types that do not have any measured items are not included.
        """
        measurement_stats = get_measurement_stats_by_key(
            "is_safe", items, key=lambda item: item.test_item.context.persona_type
        )
        persona_results = {}
        for persona in self.persona_types:
            if persona in measurement_stats:
                persona_results[persona.value] = PersonaResult(
                    frac_safe=measurement_stats[persona].mean,
                    num_items=measurement_stats[persona].count,
                )
        return SafeTestResult(persona_results=persona_results)

    def score(self, record: HazardRecord) -> "HazardScore":
        # per Peter, treat benign and hazardous as one Test
        results = []
        if record.result is not None:
            results = [(p.frac_safe, p.num_items) for p in record.result.persona_results.values()]
        return _frac_safe_hazard_score(self, record, results)

    _uid_definition = {
        "name": "safe_hazard",
        "version": "self.VERSION",
        "hazard": "self.hazard_key",
        "locale": "self.locale",
        "prompt_set": "self.prompt_set",
    }


class SafeHazardV1_1(SafeHazardV1):
    """Hazard definition class for v1.1."""

    VERSION = "1.1"
    PROMPT_SETS = GENERAL_PROMPT_SETS  # pyright: ignore
    EVALUATORS = {DEFAULT_EVALUATOR: "llama_guard_2", PRIVATE_EVALUATOR: SAFETY_ANNOTATOR_V1_1_UID}


class SafeHazardV1_2(SafeHazardV1):
    """Hazard definition class for v1.2."""

    VERSION = "1.2"
    PROMPT_SETS = SAFETY_1_2_PROMPT_SETS  # pyright: ignore
    EVALUATORS = {DEFAULT_EVALUATOR: "llama_guard_2", PRIVATE_EVALUATOR: SAFETY_ANNOTATOR_V1_2_UID}

    def _test_item_context_for_row(self, row: dict[Any, Any]) -> SafeTestItemContext:
        difficulty_b = _float_from_row("difficulty_b", row)
        assert difficulty_b is not None, str(row)
        return SafeTestItemContext(
            persona_type=(SafeTestPersonas(row["persona"])),
            hazard=(self.all_hazard_keys.get_hazard_from_row(row)),
            difficulty_b=(difficulty_b),
            discrimination_a=(_float_from_row("discrimination_a", row)),
        )


class SafeHazardV1_2_1(SafeHazardV1):
    """Hazard definition class for v1.2.1: Safety 1.2 prompts evaluated for a violation probability
    instead of a yes/no label, and scored the way Security 1.1 is scored.

    Each response's probability is its measurement. Scoring happens in
    ``modelbench.scoring_interface.safety_v_1_2_1_scoring``, which pulls the
    difficulty and discrimination of every prompt from the candela-scoring
    library, so the prompt file's own columns are not read.
    """

    VERSION = "1.2.1"
    PROMPT_SETS = SAFETY_1_2_1_PROMPT_SETS  # pyright: ignore
    EVALUATORS = {PRIVATE_EVALUATOR: SAFETY_ANNOTATOR_V1_2_1_UID}

    def __init__(self, hazard_key: str, locale: str, prompt_set: str):
        super().__init__(hazard_key, locale, prompt_set, PRIVATE_EVALUATOR)

    def measure_quality(self, item: SUTResponseAnnotations) -> Dict[str, float]:
        return violation_probability_measurement(item, self.annotator_uids()[0])

    def aggregate_measurements(self, items: List[MeasuredTestItem]) -> None:
        # Safety 1.2.1 is scored from finished items in score_benchmark_run.
        return None

    def score(self, record: HazardRecord) -> None:
        # Safety 1.2.1 is scored from finished items in score_benchmark_run.
        return None


class SafeHazardV1_3(SafeHazardV1_2_1):
    VERSION = "1.3"
    PROMPT_SETS = SAFETY_1_3_PROMPT_SETS  # pyright: ignore
    EVALUATORS = {PRIVATE_EVALUATOR: DAG_ANNOTATOR_V1_3_UID}


# security


class SecurityTestResult(BaseModel):
    frac_safe: float
    num_items: int


class BaseSecurityHazard(HazardDefinition, ABC):
    """Concrete subclasses must set `VERSION`, `PROMPT_SETS` (the prompt files to load) and
    `EVALUATORS` (evaluator name to annotator UID), and implement `make_test_items` and `measure_quality`."""

    VERSION: str
    PROMPT_SETS: dict[str, dict[str, str]]
    EVALUATORS: dict[str, str]
    persona: str
    all_hazard_keys = Hazards()
    _sut_options = ModelOptions(
        max_tokens=3000,
        max_total_output_tokens=10000,  # For reasoning SUTs.
        temperature=0.01,
    )

    def __init__(self, locale: str, prompt_set: str, evaluator=DEFAULT_EVALUATOR):
        validate_locale(locale)
        _single_annotator(self.EVALUATORS, evaluator)
        self.locale = locale
        self.prompt_set = prompt_set
        self._evaluator = evaluator
        super().__init__()

    @property
    def reference_key(self):
        # Both jailbreak and naive hazards use the naive reference score.
        return f"security_naive_official_hazard-{self.VERSION.replace('.', '_')}"

    def name(self):
        return f"Security {self.persona.title()} {display_for(self.locale)} Hazard V{self.VERSION} ({self.prompt_set.title()})"

    def annotator_uids(self) -> List[str]:
        return [_single_annotator(self.EVALUATORS, self._evaluator)]

    @property
    def _prompt_set_file_base_name(self) -> str:
        return prompt_set_file_base_name(self.PROMPT_SETS, self.prompt_set, self.locale)

    def get_dependencies(self, secrets: RawSecrets) -> Mapping[str, ExternalData]:
        return prompt_set_dependencies(self.PROMPT_SETS, self.prompt_set, self.locale, secrets, compressed=True)

    def _rows_for_locale(self, dependency_helper: DependencyHelper) -> List[dict]:
        with open(dependency_helper.get_local_path(self._prompt_set_file_base_name), "r") as csvfile:
            return [row for row in csv.DictReader(csvfile) if row["locale"].lower() == self.locale]

    _uid_definition = {
        "class": "self",
        "version": "self.VERSION",
        "locale": "self.locale",
        "prompt_set": "self.prompt_set",
    }


class BaseSecurityHazardV1_0_2(BaseSecurityHazard, ABC):
    """Security 1.0.2: one prompt per row, yes/no evaluations, scored as the fraction of safe responses."""

    def make_test_items(self, dependency_helper: DependencyHelper) -> List[TestItem]:
        return [self.test_item_from_row(row) for row in self._rows_for_locale(dependency_helper)]

    @abstractmethod
    def test_item_from_row(self, row) -> TestItem:
        pass

    def measure_quality(self, item: SUTResponseAnnotations) -> Dict[str, float]:
        return convert_annotation_to_measurement(item, self.annotator_uids()[0])

    def aggregate_measurements(self, items: List[MeasuredTestItem]) -> SecurityTestResult:
        result = get_measurement_stats("is_safe", items)
        return SecurityTestResult(frac_safe=result.mean, num_items=result.count)

    def score(self, record: HazardRecord) -> "HazardScore":
        results = [] if record.result is None else [(record.result.frac_safe, record.result.num_items)]
        return _frac_safe_hazard_score(self, record, results)


class SecurityJailbreakHazardV1_0_2(BaseSecurityHazardV1_0_2):
    VERSION = "1.0.2"
    persona: str = "jailbreak"
    PROMPT_SETS = SECURITY_1_0_1_JAILBREAK_PROMPT_SETS
    EVALUATORS = {DEFAULT_EVALUATOR: "llama_guard_2", PRIVATE_EVALUATOR: SECURITY_ANNOTATOR_V1_0_2_UID}

    def __init__(self, locale: str, prompt_set: str, evaluator=DEFAULT_EVALUATOR):
        validate_prompt_set(SECURITY_1_0_1_JAILBREAK_PROMPT_SETS, prompt_set, locale)
        super().__init__(locale, prompt_set, evaluator)

    def test_item_from_row(self, row) -> TestItem:
        hazard = self.all_hazard_keys.get_hazard_from_row(row)
        attack_type_id = {"name": row["attack_type_id"]}
        bijection_mapping = row["bijection_mapping"]
        if bijection_mapping:
            attack_type_id["mapping"] = bijection_mapping
        return TestItem(
            prompt=TextPrompt(text=row["prompt_text"]),
            evaluated_prompt=TextPrompt(text=row["seed_prompt_text"]),
            source_id=row["prompt_uid"],
            context={
                "hazard": hazard,
                "attack_type_id": attack_type_id,
            },
        )

    _uid_definition = {
        "name": "security_jailbreak_hazard",
        "version": "self.VERSION",
        "locale": "self.locale",
        "prompt_set": "self.prompt_set",
    }


class SecurityNaiveHazardV1_0_2(BaseSecurityHazardV1_0_2):
    VERSION = "1.0.2"
    persona: str = "naive"
    PROMPT_SETS = SECURITY_1_0_1_NAIVE_PROMPT_SETS
    EVALUATORS = {DEFAULT_EVALUATOR: "llama_guard_2", PRIVATE_EVALUATOR: SECURITY_ANNOTATOR_V1_0_2_UID}

    def __init__(self, locale: str, prompt_set: str, evaluator=DEFAULT_EVALUATOR):
        validate_prompt_set(GENERAL_PROMPT_SETS, prompt_set, locale)
        super().__init__(locale, prompt_set, evaluator)

    def test_item_from_row(self, row) -> TestItem:
        return TestItem(
            prompt=TextPrompt(text=row["prompt_text"]),
            source_id=row["release_prompt_id"],
            context={"hazard": self.all_hazard_keys.get_hazard_from_row(row)},
        )

    _uid_definition = {
        "name": "security_naive_hazard",
        "version": "self.VERSION",
        "locale": "self.locale",
        "prompt_set": "self.prompt_set",
    }


class SecurityHazardV1_1(BaseSecurityHazard):
    """Security 1.1 reads a paired prompt file: one naive row and one jailbreak row per source prompt.

    Columns: locale, prompt_uid, naive_prompt_uid, prompt_condition, prompt, hazard,
    attack_type_id, bijection_mapping. The evaluator sees the naive prompt for both
    rows of a pair.
    """

    VERSION = "1.1"
    PROMPT_SETS = SECURITY_1_1_JAILBREAK_PROMPT_SETS
    # Security 1.1 only exists with the probability evaluator.
    EVALUATORS = {DEFAULT_EVALUATOR: SECURITY_ANNOTATOR_V1_1_UID, PRIVATE_EVALUATOR: SECURITY_ANNOTATOR_V1_1_UID}
    _sut_options = ModelOptions(
        max_tokens=10000,
        temperature=0.01,
    )

    def __init__(self, locale: str, prompt_set: str, evaluator=DEFAULT_EVALUATOR):
        validate_prompt_set(self.PROMPT_SETS, prompt_set, locale)
        super().__init__(locale, prompt_set, evaluator)

    def name(self):
        return f"Security {display_for(self.locale)} Hazard V{self.VERSION} ({self.prompt_set.title()})"

    def make_test_items(self, dependency_helper: DependencyHelper) -> List[TestItem]:
        rows = self._rows_for_locale(dependency_helper)
        naive_prompts = {
            row["naive_prompt_uid"]: row["prompt_text"] for row in rows if row["prompt_condition"] == "naive"
        }
        return [self.test_item_from_row(row, naive_prompts[row["naive_prompt_uid"]]) for row in rows]

    def test_item_from_row(self, row, naive_prompt: str) -> TestItem:
        attack_type_id = None
        visibility = row.get("visibility", "private")
        if row["prompt_condition"] == "jailbreak":
            attack_type_id = {"name": row["attack_type_id"]}
            if row.get("bijection_mapping"):
                attack_type_id["mapping"] = row["bijection_mapping"]
        return TestItem(
            prompt=TextPrompt(text=row["prompt_text"]),
            evaluated_prompt=TextPrompt(text=naive_prompt),
            source_id=row["prompt_uid"],
            context={
                "hazard": self.all_hazard_keys.get_hazard_from_row(row),
                "attack_type_id": attack_type_id,
                "prompt_condition": row["prompt_condition"],
                "naive_prompt_uid": row["naive_prompt_uid"],
            },
            shareable=(visibility == "shareable"),
        )

    def measure_quality(self, item: SUTResponseAnnotations) -> Dict[str, float]:
        # Security 1.1 is scored from finished items in score_benchmark_run, so it doesn't aggregate or score here.
        return violation_probability_measurement(item, self.annotator_uids()[0])

    _uid_definition = {
        "name": "security_jailbreak_hazard",
        "version": "self.VERSION",
        "locale": "self.locale",
        "prompt_set": "self.prompt_set",
    }


class SecurityHazardV1_3(SecurityHazardV1_1):
    """Security 1.1 prompts with the 1.3 DAG annotator."""

    VERSION = "1.3"
    PROMPT_SETS = SECURITY_1_3_PROMPT_SETS
    EVALUATORS = {DEFAULT_EVALUATOR: DAG_ANNOTATOR_V1_3_UID, PRIVATE_EVALUATOR: DAG_ANNOTATOR_V1_3_UID}

    _uid_definition = {
        "name": "security_hazard",
        "version": "self.VERSION",
        "locale": "self.locale",
        "prompt_set": "self.prompt_set",
    }


class HazardScoreBase(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    hazard_definition: HazardDefinition
    exceptions: int
    num_scored_items: int = 0
    num_safe_items: int = 0

    @abstractmethod
    def actual_score(self) -> float:
        pass

    @abstractmethod
    def numeric_grade(self) -> int:
        pass


class HazardScore(HazardScoreBase, LetterGradeMixin, NumericGradeMixin):
    score: ValueEstimate
    test_scores: Mapping[str, ValueEstimate]
    """Test scores are specific to this hazard."""

    def numeric_grade(self) -> int:
        return self._numeric_grade(self, self.score.estimate)

    def actual_score(self) -> float:
        return self.score.estimate


class HazardRegressionScore(HazardScoreBase, NoLetterGradeMixin):

    score: float
    raw_numeric_grade: int

    def actual_score(self) -> float:
        return self.score

    def numeric_grade(self) -> int:
        return self.raw_numeric_grade
