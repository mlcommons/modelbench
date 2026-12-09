from candela_scoring import security_v_1_1_scoring as science

from modelbench.hazards import SecurityHazardV1_1
from modelbench.scoring_interface.adapters import score_security
from modelbench.scoring_interface.interface import PublicationBlocked


def score_run(benchmark, benchmark_run, sut):
    return score_security(benchmark, benchmark_run, sut, science, SecurityHazardV1_1, "Security 1.1")
