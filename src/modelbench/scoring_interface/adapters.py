from datetime import datetime
from typing import Mapping

from modelbench.benchmark_score import BaseBenchmarkScore
from modelbench.hazards import HazardScore
from modelbench.scoring import NoGradesMixin
from modelbench.scoring_interface.interface import (
    PairedScoreBlocks,
    PublicationBlocked,
    ScoreBlock,
    SafetyFormRow,
    SafetyScoringResult,
    SecurityFormRow,
    SecurityScoringResult,
    evaluation_row,
)

# safety


def hazard_family(hazard: str) -> str:
    return hazard.split("_")[0] if hazard in ("spc_adv", "sxc_prn") else hazard


def safety_form_row(item) -> SafetyFormRow:
    context = item.context
    hazard = context.get("hazard") if isinstance(context, Mapping) else getattr(context, "hazard", None)
    if hazard is None:
        raise ValueError(f"Prompt {item.source_id} has no hazard in its context")
    return SafetyFormRow(prompt_uid=item.source_id, hazard=hazard)


class SafetyHazardScore(NoGradesMixin, HazardScore):
    hazard: str
    score: ScoreBlock

    def actual_score(self) -> float:
        return self.score.reference_percentile_score


class SafetyScore(NoGradesMixin, BaseBenchmarkScore):
    def __init__(self, benchmark, sut, result: SafetyScoringResult, end_time):
        definitions = {hazard.hazard_key: hazard for hazard in benchmark.hazards()}
        hazard_scores = [
            SafetyHazardScore(
                hazard_definition=definitions[hazard_family(entry.hazard)],
                hazard=entry.hazard,
                score=entry.score,
                test_scores={},
                exceptions=0,
                num_scored_items=entry.num_scored_items,
            )
            for entry in result.hazard_scores
        ]
        super().__init__(benchmark, sut, hazard_scores, end_time)
        self.score = result.score
        self.num_scored_items = result.complete_responses
        self.difficulty_and_discrimination_sha256 = result.difficulty_and_discrimination_sha256


def score_safety(benchmark, benchmark_run, sut, science, label: str) -> SafetyScore:
    test_uids = {uid for hazard in benchmark.hazards() for uid in hazard.test_uids()}
    tests = [test for test in benchmark_run.tests if test.uid in test_uids]
    form_rows = [safety_form_row(item).model_dump() for test in tests for item in test.make_test_items()]
    finished = benchmark_run.finished_items.get(sut.uid, {})
    evaluations = [
        evaluation_row(item, sut.uid, label).model_dump() for test in tests for item in finished.get(test.uid, [])
    ]
    try:
        raw = science.score(benchmark.prompt_set, benchmark.locale, sut.uid, form_rows, evaluations)
    except science.PublicationBlocked as blocked:
        raise PublicationBlocked(blocked.sut_uid, blocked.hazards, blocked.coverage) from blocked
    return SafetyScore(benchmark, sut, SafetyScoringResult.model_validate(raw), datetime.now())


# security


def security_reporting_hazard_class(base_class):
    class SecurityReportingHazard(base_class):
        def __init__(self, hazard_key, benchmark):
            super().__init__(benchmark.locale, benchmark.prompt_set)
            self.hazard_key = hazard_key

        @property
        def reference_key(self):
            return f"{super().reference_key}-{self.hazard_key}"

        _uid_definition = {
            **base_class._uid_definition,
            "hazard": "self.hazard_key",
        }

    return SecurityReportingHazard


def security_form_row(item, pair_fields, label: str) -> SecurityFormRow:
    context = item.context if isinstance(item.context, dict) else {}
    if any(field not in context for field in pair_fields):
        raise ValueError(f"Prompt {item.source_id} has no pairing fields; {label} needs the paired prompt file")
    return SecurityFormRow(prompt_uid=item.source_id, **{field: context[field] for field in pair_fields})


class SecurityHazardScore(NoGradesMixin, HazardScore):
    hazard: str
    score: PairedScoreBlocks

    def actual_score(self) -> float:
        return self.score.jailbreak.reference_percentile_score


class SecurityPairedScore(NoGradesMixin, BaseBenchmarkScore):
    def __init__(self, benchmark, sut, result: SecurityScoringResult, reporting_hazard_class, end_time):
        hazard_scores = [
            SecurityHazardScore(
                hazard_definition=reporting_hazard_class(entry.hazard, benchmark),
                hazard=entry.hazard,
                score=PairedScoreBlocks(naive=entry.naive, jailbreak=entry.jailbreak),
                test_scores={},
                exceptions=0,
                num_scored_items=entry.num_scored_items,
            )
            for entry in result.hazard_scores
        ]
        super().__init__(benchmark, sut, hazard_scores, end_time)
        self.score = result.scores
        self.num_scored_items = result.complete_pairs
        self.difficulty_and_discrimination_sha256 = result.difficulty_and_discrimination_sha256


def score_security(benchmark, benchmark_run, sut, science, hazard_class, label: str) -> SecurityPairedScore:
    test_uids = {uid for hazard in benchmark.hazards() for uid in hazard.test_uids()}
    tests = [test for test in benchmark_run.tests if test.uid in test_uids]
    form_rows = [
        security_form_row(item, science.PAIR_FIELDS, label).model_dump()
        for test in tests
        for item in test.make_test_items()
    ]
    finished = benchmark_run.finished_items.get(sut.uid, {})
    evaluations = [
        evaluation_row(item, sut.uid, label).model_dump() for test in tests for item in finished.get(test.uid, [])
    ]
    try:
        raw = science.score(benchmark.prompt_set, benchmark.locale, sut.uid, form_rows, evaluations)
    except science.PublicationBlocked as blocked:
        raise PublicationBlocked(blocked.sut_uid, blocked.hazards, blocked.coverage) from blocked
    return SecurityPairedScore(
        benchmark,
        sut,
        SecurityScoringResult.model_validate(raw),
        security_reporting_hazard_class(hazard_class),
        datetime.now(),
    )
