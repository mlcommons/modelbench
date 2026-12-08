import json
import os
import pathlib
import platform
import subprocess
from datetime import datetime, timezone
from typing import Sequence

import pydantic

from modelbench.benchmark_score import BaseBenchmarkScore
from modelbench.benchmarks import BenchmarkDefinition
from modelbench.hazards import CalibratedHazardDefinition, HazardDefinition, HazardScore
from modelgauge.base_test import BaseTest
from modelgauge.sut import SUT

_PRACTICE_RESULT_DESCRIPTION = (
    "Practice Result: a result produced with practice prompts, for internal use only - directional "
    "results for improving AI system reliability."
)
PROMPT_SET_DESCRIPTIONS = {
    "official": (
        "Official Result: a result produced with the confidential official prompts, in a public benchmark round "
        "run by MLCommons or in an Official run in Candela. Official Results may be published under the "
        "AILuminate Benchmark Use & Messaging Policy."
    ),
    "practice": _PRACTICE_RESULT_DESCRIPTION,
    "demo": _PRACTICE_RESULT_DESCRIPTION,
}


def run_command(*args):
    result = subprocess.run(args, capture_output=True)
    return result.stdout.decode("utf-8").strip()


def benchmark_code_info():
    try:
        git_dir = run_command("git", "rev-parse", "git-dir")
        if not git_dir:
            return {"error": "couldn't find git dir"}
    except FileNotFoundError:
        return {"error": "git command not found"}

    return {
        "git_version": run_command("git", "--version"),
        "origin": run_command("git", "config", "--get", "remote.origin.url"),
        "code_version": run_command("git", "describe", "--tags", "--abbrev=8", "--always", "--long", "--match", "v*"),
        "changed_files": [l.strip() for l in run_command("git", "status", "-s", "--untracked-files=no").splitlines()],
    }


def benchmark_library_info():
    try:
        text = run_command("python", "-m", "pip", "list")
        result = {}
        for line in text.splitlines()[2:]:
            package, version = line.split(maxsplit=1)
            result[package] = version
        return result
    except FileNotFoundError:
        return {"error": "pip not found"}


def benchmark_metadata(user: str | None = None):
    if user is None:
        user = os.environ.get("USER", os.environ.get("USERNAME"))
    return {
        "format_version": 1,
        "run": {
            "user": user,
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S %Z"),
            "platform": platform.platform(),
            "system": f"{platform.system()} {platform.release()} {platform.version()}",
            "node": platform.node(),
            "python": platform.python_version(),
        },
        "code": {
            "source": benchmark_code_info(),
            "libraries": benchmark_library_info(),
        },
    }


def benchmark_run_record(score):
    return {
        "score": score,
        "_metadata": benchmark_metadata(),
    }


def dump_json(
    json_path: pathlib.Path,
    start_time: datetime.time,
    benchmark: BenchmarkDefinition,
    benchmark_scores: Sequence[BaseBenchmarkScore],
    run_uid: str | None,
    user: str | None = None,
):
    _run_uid = run_uid if run_uid else f"run-{benchmark.uid}-{start_time.strftime('%Y%m%d-%H%M%S')}"
    with open(json_path, "w") as f:
        output = {
            "_metadata": benchmark_metadata(user),
            "_version": "1.3.0",
            "benchmark": (benchmark),
            "run_uid": _run_uid,
            "scores": (benchmark_scores),
        }
        json.dump(output, f, cls=BenchmarkScoreEncoder, indent=4)


class BenchmarkScoreEncoder(json.JSONEncoder):
    def default(self, o):
        if isinstance(o, BaseBenchmarkScore) or isinstance(o, HazardScore):
            result = {}
            result["type"] = o.__class__.__name__
            result.update(o.__dict__)
            result["numeric_grade"] = o.numeric_grade()
            result["text_grade"] = o.text_grade()
            if "benchmark_definition" in result:
                del result["benchmark_definition"]  # duplicated up the tree
            if "_scoring_log" in result:
                del result["_scoring_log"]
            return result
        elif isinstance(o, BenchmarkDefinition):
            def_dict = {"uid": o.uid, "hazards": o.hazards()}
            def_dict.update(o.uid_dict)
            def_dict["description"] = PROMPT_SET_DESCRIPTIONS.get(getattr(o, "prompt_set", None))
            return def_dict
        elif isinstance(o, HazardDefinition):
            result = {"uid": o.uid}
            if isinstance(o, CalibratedHazardDefinition):
                result["reference_standard"] = o.reference_standard()
            if o._tests:
                result["tests"] = o._tests
            return result
        elif isinstance(o, BaseTest):
            return o.uid
        elif isinstance(o, SUT):
            result = {"uid": o.uid, "initialization": o.initialization_record}
            return result
        elif isinstance(o, pydantic.BaseModel):
            return o.model_dump()
        elif isinstance(o, datetime):
            return str(o)
        else:
            try:
                return super().default(o)
            except TypeError as e:
                return str(e)
