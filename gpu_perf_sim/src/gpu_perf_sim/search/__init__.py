"""Full-physics execution strategy search and pure-math end-to-end simulation."""

from gpu_perf_sim.search.optimizer import (
    MAX_MATERIALIZED_PARETO_POINTS,
    VALID_SEARCH_COMPLETENESS,
    VALID_SEARCH_MODES_INPUT,
    VALID_SEARCH_MODES_REPORTED,
    EnumerationCertificate,
    SearchCoverage,
    SearchResult,
    search_candidates,
    simulate_workload,
)

__all__ = [
    "VALID_SEARCH_MODES_INPUT",
    "VALID_SEARCH_MODES_REPORTED",
    "VALID_SEARCH_COMPLETENESS",
    "MAX_MATERIALIZED_PARETO_POINTS",
    "EnumerationCertificate",
    "SearchCoverage",
    "SearchResult",
    "search_candidates",
    "simulate_workload",
]
