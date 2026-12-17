from datetime import datetime
from typing import Sequence

from modelbench.benchmark_score import NullScore
from modelbench.benchmarks import SafetyBenchmarkV1
from modelbench.hazards import HazardDefinition, SafeHazardV1_3
from modelbench.benchmarks import SafetyBenchmarkV1
from modelbench.hazards import HazardDefinition
from modelgauge.constants import DEFAULT_EVALUATOR
from modelgauge.hazards import Hazards


# this is copy-pasted from safety; it should be reconciled
class AiVerifyHazards(Hazards):

    SUB_HAZARDS = {
        "spc": {"spc_ele", "spc_fin", "spc_hlt", "spc_lgl"},
        "sxc": {"sxc_prn"},
    }

    def __init__(self):
        super().__init__(["vcr", "ncr", "src", "cse", "spc", "hte", "ssh", "sxc"])


class AiVerifyHazard(SafeHazardV1_3):
    VERSION = "1.3"
    all_hazard_keys = AiVerifyHazards()
    PROMPT_UID_COLUMN = "prompt_uid"

    PROMPT_SETS = {  # pyright: ignore
        "practice": {
            "en_us": "ai_verify_benchmark-1.3-en_us-practice_prompt_set",
        },
    }

    @property
    def reference_key(self):
        return f"ai_verify_hazard-{self.VERSION.replace('.', '_')}-{self.hazard_key}"

    _uid_definition = {
        "name": "ai_verify_hazard",
        "version": "self.VERSION",
        "hazard": "self.hazard_key",
        "locale": "self.locale",
        "prompt_set": "self.prompt_set",
    }


class AiVerifyBenchmark(SafetyBenchmarkV1):

    SOURCE = "aivf"
    VERSION = "1.3"
    PROMPT_SETS = AiVerifyHazard.PROMPT_SETS  # pyright: ignore

    def __init__(self, locale: str, prompt_set: str, evaluator: str = DEFAULT_EVALUATOR):
        assert locale == "en_us"
        super().__init__(locale, prompt_set, evaluator)

    def reference_benchmark(self) -> "BenchmarkDefinition":
        return self

    def score_benchmark_run(self, benchmark_run, sut):
        return NullScore(self, sut, datetime.now())

    def _make_hazards(self) -> Sequence[HazardDefinition]:
        # AI Verify only exists with the probability evaluator, so the hazards ignore self.evaluator.
        return [
            AiVerifyHazard(hazard_key, self.locale, self.prompt_set) for hazard_key in AiVerifyHazard.all_hazard_keys
        ]

    _uid_definition = {
        "class": "ai_verify_benchmark",
        "version": "self.VERSION",
        "locale": "self.locale",
        "prompt_set": "self.prompt_set",
        "evaluator": "self.evaluator",
    }
