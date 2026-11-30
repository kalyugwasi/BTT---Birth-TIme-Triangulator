"""Empirical research validation module for Birth Time Rectification.

Validates candidate birth times against held-out events, random candidate baselines,
and interval-wide score distributions without fabricating statistical significance.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Tuple

from birth_time_research.data.db import (
    DEFAULT_DB_PATH,
    get_candidate_charts,
    get_candidate_scores,
    get_events,
    get_experiment,
    save_candidate_scores,
)
from birth_time_research.events.event_schema import LifeEvent
from birth_time_research.events.event_scoring import CandidateScore, score_all_candidates
from birth_time_research.experiments.refinement import CandidateRegion, identify_high_scoring_regions


@dataclass
class ValidationSummary:
    """Rigorous empirical validation findings for a candidate time experiment."""
    experiment_id: int
    selected_candidate_id: int
    selected_candidate_time: str
    selected_candidate_lagna: str
    training_score: float
    validation_score: float
    total_training_events: int
    total_validation_events: int
    interval_mean_validation_score: float
    random_baseline_mean: float
    random_baseline_std: float
    random_sample_size: int
    percentile_rank: float
    performance_delta: float
    is_reliable: bool
    verdict: str
    candidate_regions: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def validate_experiment(
    experiment_id: int,
    random_seed: int = 42,
    num_random_samples: int = 50,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> ValidationSummary:
    """Conduct empirical validation of an experiment's top candidate on held-out events.

    Protocol:
    1. Retrieve training and held-out validation events.
    2. Retrieve or calculate candidate training scores.
    3. Identify top training candidate and multiple high-scoring regions.
    4. Score all candidates on held-out validation events.
    5. Compare top candidate's validation score against:
       - The mean validation score of the entire interval.
       - An empirical sample of random candidate times.
    6. If the top candidate fails to outperform random candidates by a meaningful margin,
       report that no reliable candidate was identified.

    Args:
        experiment_id: Experiment ID in database.
        random_seed: Seed for reproducible random candidate sampling.
        num_random_samples: Number of random candidate times to sample for baseline.
        db_path: Path to SQLite research.db.

    Returns:
        ValidationSummary object.
    """
    exp = get_experiment(experiment_id, db_path)
    if not exp:
        raise ValueError(f"Experiment ID {experiment_id} not found.")

    charts = get_candidate_charts(experiment_id, db_path)
    if not charts:
        raise ValueError(f"No candidate charts found for experiment {experiment_id}.")

    chart_by_id = {c["candidate_id"]: c for c in charts}
    events_raw = get_events(experiment_id, db_path=db_path)

    training_events = [LifeEvent.from_dict(e) for e in events_raw if e["is_training"]]
    validation_events = [LifeEvent.from_dict(e) for e in events_raw if not e["is_training"]]

    if not training_events:
        raise ValueError("Cannot perform validation: Experiment contains zero training events.")

    # 1. Score on training events
    train_scores_db = get_candidate_scores(experiment_id, "training", db_path)
    if not train_scores_db:
        scored = score_all_candidates(charts, training_events)
        save_candidate_scores(experiment_id, [s.to_dict() for s in scored], "training", db_path)
        train_scores_db = get_candidate_scores(experiment_id, "training", db_path)

    top_train_candidate = train_scores_db[0]
    selected_id = top_train_candidate["candidate_id"]
    selected_train_score = top_train_candidate["total_score"]
    selected_chart = chart_by_id[selected_id]
    selected_time = selected_chart.get("birth_time_local", selected_chart.get("local_timestamp", ""))
    selected_lagna = f"{selected_chart.get('lagna_sign_name', '')} {selected_chart.get('lagna_degree', 0.0):.2f}°"

    # Identify candidate regions
    score_objs = [CandidateScore(
        candidate_id=s["candidate_id"],
        total_score=s["total_score"],
        event_scores={},
        matched_rules=[],
        unmatched_rules=[],
        unevaluated_events=[],
    ) for s in train_scores_db]
    regions = identify_high_scoring_regions(score_objs, charts, top_k_regions=3)

    # 2. Score on held-out validation events
    if not validation_events:
        return ValidationSummary(
            experiment_id=experiment_id,
            selected_candidate_id=selected_id,
            selected_candidate_time=selected_time,
            selected_candidate_lagna=selected_lagna,
            training_score=selected_train_score,
            validation_score=0.0,
            total_training_events=len(training_events),
            total_validation_events=0,
            interval_mean_validation_score=0.0,
            random_baseline_mean=0.0,
            random_baseline_std=0.0,
            random_sample_size=0,
            percentile_rank=0.0,
            performance_delta=0.0,
            is_reliable=False,
            verdict="Inconclusive: No held-out validation events were provided for testing.",
            candidate_regions=[r.to_dict() for r in regions],
        )

    # Compute validation scores for all candidates
    val_scored_objs = score_all_candidates(charts, validation_events)
    save_candidate_scores(experiment_id, [s.to_dict() for s in val_scored_objs], "validation", db_path)
    val_score_by_id = {s.candidate_id: s.total_score for s in val_scored_objs}

    selected_val_score = val_score_by_id.get(selected_id, 0.0)
    all_val_scores = list(val_score_by_id.values())
    interval_mean_val = sum(all_val_scores) / len(all_val_scores)

    # 3. Random candidate baseline simulation
    rng = random.Random(random_seed)
    candidate_ids = [c["candidate_id"] for c in charts]
    sampled_ids = rng.choices(candidate_ids, k=num_random_samples)
    sampled_val_scores = [val_score_by_id.get(cid, 0.0) for cid in sampled_ids]

    rand_mean = sum(sampled_val_scores) / len(sampled_val_scores)
    variance = sum((x - rand_mean) ** 2 for x in sampled_val_scores) / max(1, len(sampled_val_scores) - 1)
    rand_std = math.sqrt(variance)

    # Percentile rank of selected candidate in the distribution of all candidates
    rank_count = sum(1 for v in all_val_scores if v <= selected_val_score)
    percentile_rank = (rank_count / len(all_val_scores)) * 100.0
    delta = selected_val_score - rand_mean

    # Empirical reliability criteria:
    # Selected candidate must score strictly higher than random baseline mean,
    # have a positive validation score, and place in the top 20% (percentile >= 80%).
    if selected_val_score <= 0.0 or selected_val_score <= rand_mean or percentile_rank < 80.0:
        is_reliable = False
        verdict = (
            f"No reliable candidate was identified. The top candidate from training events "
            f"(Candidate #{selected_id} at {selected_time}) did not reliably outperform random "
            f"candidate times on held-out validation events (Score: {selected_val_score:.2f} vs "
            f"Random Baseline Mean: {rand_mean:.2f}, {percentile_rank:.1f}th percentile)."
        )
    else:
        is_reliable = True
        verdict = (
            f"Candidate #{selected_id} at {selected_time} performed better on held-out validation "
            f"events (Score: {selected_val_score:.2f}, {percentile_rank:.1f}th percentile) "
            f"compared to random candidate baselines (Mean: {rand_mean:.2f} ± {rand_std:.2f})."
        )

    return ValidationSummary(
        experiment_id=experiment_id,
        selected_candidate_id=selected_id,
        selected_candidate_time=selected_time,
        selected_candidate_lagna=selected_lagna,
        training_score=selected_train_score,
        validation_score=selected_val_score,
        total_training_events=len(training_events),
        total_validation_events=len(validation_events),
        interval_mean_validation_score=round(interval_mean_val, 4),
        random_baseline_mean=round(rand_mean, 4),
        random_baseline_std=round(rand_std, 4),
        random_sample_size=num_random_samples,
        percentile_rank=round(percentile_rank, 2),
        performance_delta=round(delta, 4),
        is_reliable=is_reliable,
        verdict=verdict,
        candidate_regions=[r.to_dict() for r in regions],
    )
