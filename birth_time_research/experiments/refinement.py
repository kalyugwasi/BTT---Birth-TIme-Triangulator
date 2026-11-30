"""Candidate ranking and interval refinement module.

Identifies multiple high-scoring candidate regions/clusters across the 120 candidates.
Enables disciplined recursive refinement:
- Accepts a narrower time interval
- Generates 120 new candidate timestamps
- Recalculates charts with PyJHora
- Re-evaluates identical event rules
- Preserves the parent experiment and records parent-child lineage
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from birth_time_research.data.db import (
    DEFAULT_DB_PATH,
    create_experiment,
    get_candidate_charts,
    get_events,
    get_experiment,
    save_candidate_charts,
    save_candidate_scores,
)
from birth_time_research.engine.chart_generator import generate_candidate_charts
from birth_time_research.engine.time_search import (
    generate_candidate_times,
    parse_datetime_with_tz,
)
from birth_time_research.events.event_schema import LifeEvent
from birth_time_research.events.event_scoring import CandidateScore, score_all_candidates


@dataclass
class CandidateRegion:
    """A contiguous or clustered time window exhibiting elevated evaluation scores."""
    region_id: int
    start_candidate_id: int
    end_candidate_id: int
    start_time: str      # HH:MM:SS or ISO
    end_time: str        # HH:MM:SS or ISO
    peak_candidate_id: int
    peak_score: float
    mean_score: float
    candidate_count: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def identify_high_scoring_regions(
    scores: List[CandidateScore],
    candidate_charts: List[Dict[str, Any]],
    top_k_regions: int = 3,
    window_radius: int = 4,
) -> List[CandidateRegion]:
    """Identify multiple candidate regions (peaks/clusters) across the candidate sequence.

    Does not collapse the search onto a single candidate automatically.
    Instead, finds distinct local maxima and spans surrounding candidate windows.

    Args:
        scores: Evaluated CandidateScore objects.
        candidate_charts: Ordered list of candidate chart records (by candidate_id 1..120).
        top_k_regions: Maximum number of distinct regions to identify.
        window_radius: Number of neighboring candidates around a peak to span the region.

    Returns:
        List of CandidateRegion objects.
    """
    if not scores or not candidate_charts:
        return []

    # Map candidate_id -> (score, chart)
    chart_by_id = {c["candidate_id"]: c for c in candidate_charts}
    score_by_id = {s.candidate_id: s.total_score for s in scores}
    n = len(candidate_charts)

    # Calculate rolling score curve across sequential candidate_id 1..N
    sequential_scores = [score_by_id.get(i, 0.0) for i in range(1, n + 1)]

    # Identify local peaks
    peaks: List[Tuple[int, float]] = []  # (candidate_id, peak_score)
    for idx in range(n):
        cand_id = idx + 1
        val = sequential_scores[idx]
        left_val = sequential_scores[idx - 1] if idx > 0 else -1.0
        right_val = sequential_scores[idx + 1] if idx < n - 1 else -1.0

        if val >= left_val and val >= right_val and val > 0:
            peaks.append((cand_id, val))

    # If no local peaks found (e.g. monotonic curve or flat), take top scored individual candidates
    if not peaks:
        sorted_cands = sorted(scores, key=lambda s: -s.total_score)
        for s in sorted_cands[:top_k_regions]:
            peaks.append((s.candidate_id, s.total_score))

    # Sort peaks by peak score descending
    peaks.sort(key=lambda p: -p[1])

    regions: List[CandidateRegion] = []
    covered_ids: set[int] = set()
    region_idx = 1

    for peak_id, peak_val in peaks:
        if peak_id in covered_ids:
            continue

        start_id = max(1, peak_id - window_radius)
        end_id = min(n, peak_id + window_radius)

        # Mark IDs as covered to ensure distinct regions
        for cid in range(start_id, end_id + 1):
            covered_ids.add(cid)

        # Extract times
        start_chart = chart_by_id.get(start_id, candidate_charts[0])
        end_chart = chart_by_id.get(end_id, candidate_charts[-1])
        start_time = start_chart.get("birth_time_local", start_chart.get("local_timestamp", ""))
        end_time = end_chart.get("birth_time_local", end_chart.get("local_timestamp", ""))

        region_scores = [score_by_id.get(cid, 0.0) for cid in range(start_id, end_id + 1)]
        mean_score = sum(region_scores) / len(region_scores) if region_scores else 0.0

        regions.append(CandidateRegion(
            region_id=region_idx,
            start_candidate_id=start_id,
            end_candidate_id=end_id,
            start_time=start_time,
            end_time=end_time,
            peak_candidate_id=peak_id,
            peak_score=peak_val,
            mean_score=round(mean_score, 4),
            candidate_count=(end_id - start_id + 1),
        ))
        region_idx += 1
        if len(regions) >= top_k_regions:
            break

    return regions


def create_refined_experiment(
    parent_experiment_id: int,
    start_time: str,
    end_time: str,
    endpoint_policy: str = "inclusive",
    candidate_count: int = 120,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> int:
    """Generate a refined child experiment spanning a narrower search interval.

    Carries forward:
    - Subject details, birthplace, coordinates, timezone
    - Training events from parent experiment
    - Linkage via parent_experiment_id
    - Recalculates 120 new charts and scores them under the same rules

    Args:
        parent_experiment_id: Database ID of original/parent experiment.
        start_time: New interval start time (HH:MM:SS or HH:MM).
        end_time: New interval end time (HH:MM:SS or HH:MM).
        endpoint_policy: 'inclusive' or 'exclusive'.
        candidate_count: Number of candidates to generate (default: 120).
        db_path: Path to research.db.

    Returns:
        Child experiment_id.
    """
    parent = get_experiment(parent_experiment_id, db_path)
    if not parent:
        raise ValueError(f"Parent experiment ID {parent_experiment_id} does not exist.")

    date_str = parent["date_of_birth"]
    tz_str = parent["timezone"]
    lat = float(parent["latitude"])
    lon = float(parent["longitude"])

    # 1. Parse and validate new interval
    start_dt = parse_datetime_with_tz(date_str, start_time, tz_str)
    end_dt = parse_datetime_with_tz(date_str, end_time, tz_str)

    # 2. Create child experiment record
    notes = (
        f"Refinement of Experiment #{parent_experiment_id}. "
        f"Narrowed search interval: {start_time} - {end_time}. "
        f"Preserves original parent without claiming narrowness implies truth."
    )
    child_exp_id = create_experiment(
        subject_id=parent["subject_id"],
        date_of_birth=date_str,
        birthplace=parent.get("birthplace"),
        latitude=lat,
        longitude=lon,
        timezone=tz_str,
        earliest_time=start_time,
        latest_time=end_time,
        endpoint_policy=endpoint_policy,
        candidate_count=candidate_count,
        parent_experiment_id=parent_experiment_id,
        notes=notes,
        db_path=db_path,
    )

    # 3. Generate 120 candidate timestamps
    is_inclusive = (endpoint_policy == "inclusive")
    timestamps = generate_candidate_times(
        start_dt=start_dt,
        end_dt=end_dt,
        num_candidates=candidate_count,
        endpoint=is_inclusive,
    )

    # 4. Recalculate 120 astrological charts
    charts = generate_candidate_charts(
        candidate_timestamps=timestamps,
        latitude=lat,
        longitude=lon,
    )
    save_candidate_charts(child_exp_id, charts, db_path)

    # 5. Evaluate the same event rules from the parent experiment
    events_raw = get_events(parent_experiment_id, db_path=db_path)
    if events_raw:
        # Copy events to child experiment
        for ev in events_raw:
            create_ev = LifeEvent.from_dict(ev)
            create_ev.experiment_id = child_exp_id
            from birth_time_research.data.db import save_event
            save_event(
                experiment_id=child_exp_id,
                event_type=create_ev.event_type,
                event_date=create_ev.event_date,
                event_time=create_ev.event_time,
                description=create_ev.description,
                is_training=create_ev.is_training,
                weight=create_ev.weight,
                metadata=create_ev.metadata,
                db_path=db_path,
            )

        # Score training and validation events
        child_charts_records = get_candidate_charts(child_exp_id, db_path)
        training_events = [LifeEvent.from_dict(e) for e in events_raw if e["is_training"]]
        validation_events = [LifeEvent.from_dict(e) for e in events_raw if not e["is_training"]]

        if training_events:
            train_scores = score_all_candidates(child_charts_records, training_events)
            save_candidate_scores(child_exp_id, [s.to_dict() for s in train_scores], "training", db_path)

        if validation_events:
            val_scores = score_all_candidates(child_charts_records, validation_events)
            save_candidate_scores(child_exp_id, [s.to_dict() for s in val_scores], "validation", db_path)

    return child_exp_id
