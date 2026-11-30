"""Experiment configuration and metadata module."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional


@dataclass
class ExperimentConfig:
    """Configuration metadata for a birth-time research experiment."""
    subject_id: str
    date_of_birth: str
    latitude: float
    longitude: float
    timezone: str
    earliest_time: str
    latest_time: str
    birthplace: Optional[str] = None
    endpoint_policy: str = "inclusive"
    candidate_count: int = 120
    parent_experiment_id: Optional[int] = None
    notes: Optional[str] = None
    ayanamsa: str = "Lahiri"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> ExperimentConfig:
        return cls(
            subject_id=data["subject_id"],
            date_of_birth=data["date_of_birth"],
            latitude=float(data["latitude"]),
            longitude=float(data["longitude"]),
            timezone=data["timezone"],
            earliest_time=data["earliest_time"],
            latest_time=data["latest_time"],
            birthplace=data.get("birthplace"),
            endpoint_policy=data.get("endpoint_policy", "inclusive"),
            candidate_count=int(data.get("candidate_count", 120)),
            parent_experiment_id=data.get("parent_experiment_id"),
            notes=data.get("notes"),
            ayanamsa=data.get("ayanamsa", "Lahiri"),
        )
