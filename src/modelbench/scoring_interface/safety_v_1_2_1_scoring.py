from candela_scoring import safety_v_1_2_1_scoring as science

from modelbench.scoring_interface.adapters import score_safety
from modelbench.scoring_interface.interface import PublicationBlocked


def score_run(benchmark, benchmark_run, sut):
    return score_safety(benchmark, benchmark_run, sut, science, "Safety 1.2.1")
