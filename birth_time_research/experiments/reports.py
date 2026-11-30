"""Research report generation module for Birth Time Rectification experiments.

Generates human-readable terminal summaries and markdown research reports.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

from birth_time_research.data.db import (
    DEFAULT_DB_PATH,
    get_candidate_charts,
    get_candidate_scores,
    get_events,
    get_experiment,
)
from birth_time_research.experiments.validation import ValidationSummary, validate_experiment


def format_research_report(
    experiment_id: int,
    validation_summary: Optional[ValidationSummary] = None,
    top_n: int = 10,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> str:
    """Generate a comprehensive text research report for an experiment."""
    exp = get_experiment(experiment_id, db_path)
    if not exp:
        return f"Error: Experiment #{experiment_id} not found."

    charts = get_candidate_charts(experiment_id, db_path)
    events = get_events(experiment_id, db_path=db_path)

    if not validation_summary and events:
        try:
            validation_summary = validate_experiment(experiment_id, db_path=db_path)
        except Exception:
            validation_summary = None

    train_scores = get_candidate_scores(experiment_id, "training", db_path)
    val_scores_dict = {
        s["candidate_id"]: s["total_score"]
        for s in get_candidate_scores(experiment_id, "validation", db_path)
    }

    lines = []
    lines.append("=" * 72)
    lines.append("        BIRTH TIME RECTIFICATION RESEARCH ENGINE - EXPERIMENT REPORT")
    lines.append("=" * 72)

    # 1. Subject & Experiment Details
    parent_note = f" (Refinement of Experiment #{exp['parent_experiment_id']})" if exp.get("parent_experiment_id") else ""
    lines.append(f"Experiment ID:       #{exp['id']}{parent_note}")
    lines.append(f"Subject Identifier:  {exp['subject_id']}")
    lines.append(f"Birth Date:          {exp['date_of_birth']}")
    if exp.get("birthplace"):
        lines.append(f"Birthplace:          {exp['birthplace']}")
    lines.append(f"Coordinates:         Lat {exp['latitude']:.4f}, Lon {exp['longitude']:.4f}")
    lines.append(f"Timezone:            {exp['timezone']}")
    lines.append(f"Search Interval:     {exp['earliest_time']} to {exp['latest_time']} ({exp['endpoint_policy']})")
    lines.append(f"Candidate Count:     {len(charts)} candidate Kundalis calculated")
    if exp.get("notes"):
        lines.append(f"Notes:               {exp['notes']}")
    lines.append("-" * 72)

    # 2. Documented Events
    train_events = [e for e in events if e["is_training"]]
    val_events = [e for e in events if not e["is_training"]]
    lines.append(f"Recorded Events:     {len(events)} total ({len(train_events)} training, {len(val_events)} held-out validation)")
    for idx, ev in enumerate(events, start=1):
        role = "TRAIN" if ev["is_training"] else "VALIDATION"
        lines.append(f"  [{idx:2d}] [{role:10s}] {ev['event_date']} - {ev['event_type']}: {ev['description']} (Weight: {ev['weight']})")
    lines.append("-" * 72)

    # 3. Top Ranked Candidate Times
    lines.append(f"TOP {min(top_n, len(train_scores))} CANDIDATE BIRTH TIMES (Ranked by Training Score):")
    lines.append(f"  {'Rank':<5} {'ID':<5} {'Local Time':<15} {'Lagna Sign':<12} {'Degree':<8} {'Train Score':<12} {'Val Score':<10}")
    lines.append("  " + "-" * 68)

    for rank, s in enumerate(train_scores[:top_n], start=1):
        cid = s["candidate_id"]
        v_score = val_scores_dict.get(cid, 0.0)
        lines.append(
            f"  {rank:<5} {cid:<5} {s['birth_time_local']:<15} {s['lagna_sign_name']:<12} "
            f"{s['lagna_degree']:<8.2f} {s['total_score']:<12.2f} {v_score:<10.2f}"
        )
    lines.append("-" * 72)

    # 4. Candidate Regions (Clusters)
    if validation_summary and validation_summary.candidate_regions:
        lines.append("IDENTIFIED HIGH-SCORING CANDIDATE REGIONS:")
        for reg in validation_summary.candidate_regions:
            lines.append(
                f"  Region #{reg['region_id']}: Window [{reg['start_time']} - {reg['end_time']}] "
                f"| Spanning {reg['candidate_count']} candidates | Peak Candidate #{reg['peak_candidate_id']} "
                f"(Score: {reg['peak_score']:.2f}, Mean: {reg['mean_score']:.2f})"
            )
        lines.append("-" * 72)

    # 5. Validation & Baseline Comparison
    if validation_summary:
        lines.append("EMPIRICAL VALIDATION & BASELINE COMPARISON:")
        lines.append(f"  Selected Candidate:     Candidate #{validation_summary.selected_candidate_id} at {validation_summary.selected_candidate_time}")
        lines.append(f"  Lagna Placement:        {validation_summary.selected_candidate_lagna}")
        lines.append(f"  Training Score:         {validation_summary.training_score:.2f}")
        lines.append(f"  Held-out Val Score:     {validation_summary.validation_score:.2f}")
        lines.append(f"  Interval Mean Val:      {validation_summary.interval_mean_validation_score:.2f}")
        lines.append(f"  Random Baseline Mean:   {validation_summary.random_baseline_mean:.2f} ± {validation_summary.random_baseline_std:.2f} (n={validation_summary.random_sample_size})")
        lines.append(f"  Empirical Percentile:   {validation_summary.percentile_rank:.1f}th percentile")
        lines.append(f"  Performance Delta:      {validation_summary.performance_delta:+.2f}")
        lines.append("")
        lines.append(f"  RELIABILITY VERDICT:    {validation_summary.verdict}")
    else:
        lines.append("VALIDATION STATUS:")
        lines.append("  No validation events available or validation not yet executed.")
    lines.append("=" * 72)

    # Scientific Disclaimer
    lines.append("RESEARCH DISCLAIMER:")
    lines.append("  This software is an empirical research tool evaluating correlation against predefined")
    lines.append("  astrological rules. A higher score reflects rule congruence, not deterministic proof")
    lines.append("  of Prarabdha, karma, or celestial causation.")
    lines.append("=" * 72)

    return "\n".join(lines)


def save_research_report(
    experiment_id: int,
    output_path: Path | str,
    top_n: int = 10,
    db_path: Path | str = DEFAULT_DB_PATH,
) -> Path:
    """Generate and save the research report to a text file."""
    report_text = format_research_report(experiment_id, top_n=top_n, db_path=db_path)
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(report_text)
    return out_file
