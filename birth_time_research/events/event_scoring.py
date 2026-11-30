"""Deterministic candidate scoring and rule application engine.

Evaluates documented life events against candidate astrological charts.
Provides transparent attribution showing:
- Total score per candidate
- Scores contributed by each event
- Which rules were applied and matched
- Which events could not be evaluated
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional
from birth_time_research.events.event_rules import (
    AstrologicalRule,
    DEFAULT_RULES,
    RuleEvaluationResult,
    get_rules_for_event,
)
from birth_time_research.events.event_schema import LifeEvent


@dataclass
class CandidateScore:
    """Evaluation score and transparent rule breakdown for a single candidate chart."""
    candidate_id: int
    total_score: float
    event_scores: Dict[str, float]
    matched_rules: List[RuleEvaluationResult]
    unmatched_rules: List[RuleEvaluationResult]
    unevaluated_events: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "total_score": round(self.total_score, 4),
            "event_scores": {k: round(v, 4) for k, v in self.event_scores.items()},
            "matched_rules": [asdict(r) for r in self.matched_rules],
            "unmatched_rules": [asdict(r) for r in self.unmatched_rules],
            "unevaluated_events": self.unevaluated_events,
            "breakdown": {
                "total_matched": len(self.matched_rules),
                "total_unmatched": len(self.unmatched_rules),
                "total_unevaluated": len(self.unevaluated_events),
            },
        }


def score_candidate_chart(
    chart_data: Dict[str, Any],
    events: List[LifeEvent],
    rules: Optional[List[AstrologicalRule]] = None,
) -> CandidateScore:
    """Evaluate a single candidate chart against a list of life events.

    Args:
        chart_data: Candidate chart dictionary (containing Lagna, planets, divisional charts).
        events: List of LifeEvent instances to evaluate.
        rules: Optional custom rule registry (defaults to DEFAULT_RULES).

    Returns:
        CandidateScore containing total points and transparent rule attribution.
    """
    active_rules = rules or DEFAULT_RULES
    candidate_id = chart_data.get("candidate_id", 0)

    total_score = 0.0
    event_scores: Dict[str, float] = {}
    matched_rules: List[RuleEvaluationResult] = []
    unmatched_rules: List[RuleEvaluationResult] = []
    unevaluated_events: List[Dict[str, Any]] = []

    for event in events:
        event_key = f"{event.event_type} ({event.event_date})"
        matching_rules = get_rules_for_event(event.event_type, active_rules)

        if not matching_rules:
            unevaluated_events.append({
                "event_type": event.event_type,
                "event_date": event.event_date,
                "description": event.description,
                "reason": f"No astrological correlation rules defined for '{event.event_type}'",
            })
            event_scores[event_key] = 0.0
            continue

        event_pts = 0.0
        for rule in matching_rules:
            result = rule.evaluate(chart_data, event)
            if result.matched:
                # Weighted score = rule score * event weight
                weighted_pts = result.score * event.weight
                event_pts += weighted_pts
                total_score += weighted_pts
                matched_rules.append(result)
            else:
                unmatched_rules.append(result)

        event_scores[event_key] = event_pts

    return CandidateScore(
        candidate_id=candidate_id,
        total_score=total_score,
        event_scores=event_scores,
        matched_rules=matched_rules,
        unmatched_rules=unmatched_rules,
        unevaluated_events=unevaluated_events,
    )


def score_all_candidates(
    candidate_charts: List[Dict[str, Any]],
    events: List[LifeEvent],
    rules: Optional[List[AstrologicalRule]] = None,
) -> List[CandidateScore]:
    """Score all candidate charts and return them ranked by total score descending.

    Args:
        candidate_charts: List of candidate chart dictionaries.
        events: List of LifeEvent instances (typically training events).
        rules: Optional custom rule list.

    Returns:
        List of CandidateScore instances sorted by total_score descending.
    """
    scores: List[CandidateScore] = []
    for chart in candidate_charts:
        c_dict = chart["chart_data"] if "chart_data" in chart else chart
        score = score_candidate_chart(c_dict, events, rules)
        scores.append(score)

    # Rank by total_score descending, then candidate_id ascending for deterministic tie-breaking
    scores.sort(key=lambda s: (-s.total_score, s.candidate_id))
    return scores
