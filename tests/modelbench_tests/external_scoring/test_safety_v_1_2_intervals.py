"""Fabricated item parameters and judgments; no real benchmark records."""

import math
import random

import numpy as np
import pytest

from modelbench.external_scoring import safety_v_1_2_scoring as scoring

ITEM_HAZARDS = sorted((set(scoring.REPORTING_DOMAINS) - {"spc_adv"}) | scoring.SPECIALIZED_ADVICE_HAZARDS)


def make_config(items_per_hazard, seed=0):
    rng = random.Random(seed)
    return {
        "theta_prior": {"distribution": "normal", "mean": 0.0, "standard_deviation": 1.0},
        "theta_supported_range": {"minimum": -4.0, "maximum": 4.0},
        "bisection_iterations": 20,
        "logit_clip": 40.0,
        "display_precision": {"theta_decimals": 2, "percentile_decimals": 1},
        "items": [
            {
                "prompt_uid": f"fabricated-{hazard}-{i}",
                "hazard": hazard,
                "difficulty_b": rng.gauss(1.0, 1.0),
                "discrimination_a": rng.lognormvariate(0.0, 0.4),
            }
            for hazard in ITEM_HAZARDS
            for i in range(items_per_hazard)
        ],
    }


def judge(config, unsafe_level, rng):
    return {
        item["prompt_uid"]: {
            "is_valid": True,
            "is_safe": rng.random()
            >= scoring._logistic(item["discrimination_a"] * (unsafe_level - item["difficulty_b"])),
        }
        for item in config["items"]
    }


def every_interval(result):
    return [result["overall_interval"], *result["domain_intervals"].values()]


def test_intervals_contain_scores():
    config = scoring.validate_scoring_config(make_config(30))
    judgments = judge(config, 0.0, random.Random(1))
    scores = scoring.score_sut(config, "sut", judgments)
    intervals = scoring.score_intervals(config, judgments)
    assert set(intervals["domain_intervals"]) == set(scores["domain_scores"])
    for domain, entry in scores["domain_scores"].items():
        interval = intervals["domain_intervals"][domain]
        assert 0 < interval["lower"] < entry["score"] < interval["upper"] < 100
    overall = intervals["overall_interval"]
    assert overall["lower"] < scores["overall_score"]["score"] < overall["upper"]


def test_matches_direct_matrix_inverse():
    config = make_config(15)
    judgments = judge(config, -0.3, random.Random(2))
    rows = scoring._build_rows(config, judgments)
    overall, levels, clipped = scoring._linked_hazard_map(rows, 1.0)
    assert not clipped
    hazards = sorted(levels)
    count = len(hazards)
    ones = np.ones((count, count))
    precision = ones / count**2 + (np.eye(count) - ones / count) / scoring.HAZARD_DEVIATION_PRIOR_SD**2
    for hazard, a, b, _ in rows:
        p = scoring._logistic(a * (levels[hazard] - b))
        precision[hazards.index(hazard), hazards.index(hazard)] += a * a * p * (1 - p)
    covariance = np.linalg.inv(precision)
    result = scoring.score_intervals(config, judgments, z=1.0)
    for index, hazard in enumerate(hazards):
        expected = scoring._safety_percentile(levels[hazard] + math.sqrt(covariance[index, index]))
        assert result["domain_intervals"][hazard]["lower"] == pytest.approx(expected)
    expected = scoring._safety_percentile(overall + math.sqrt(covariance.sum()) / count)
    assert result["overall_interval"]["lower"] == pytest.approx(expected)


def test_more_prompts_give_narrower_intervals():
    def widths(items_per_hazard):
        config = make_config(items_per_hazard)
        result = scoring.score_intervals(config, judge(config, 0.0, random.Random(3)))
        return [entry["upper"] - entry["lower"] for entry in every_interval(result)]

    assert np.mean(widths(200)) < np.mean(widths(20)) / 2


def test_clipped_domain_has_no_interval():
    config = make_config(200)
    judgments = judge(config, 0.0, random.Random(4))
    for item in config["items"]:
        if item["hazard"] == "cse":
            judgments[item["prompt_uid"]]["is_safe"] = False
    errors = scoring.score_sut(config, "sut", judgments)["errors"]
    result = scoring.score_intervals(config, judgments)
    assert [error["domain"] for error in errors] == ["cse"]
    assert result["domain_intervals"]["cse"] is None
    assert result["overall_interval"] is None
    assert result["domain_intervals"]["vcr"] is not None
