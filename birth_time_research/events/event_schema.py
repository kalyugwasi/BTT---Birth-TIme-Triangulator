"""Life event schema and validation module.

Defines standardized documented life events for Birth Time Rectification research.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional


class EventType(str, Enum):
    """Recognized life event categories for astrological research."""
    MARRIAGE = "Marriage"
    RELATIONSHIP = "Relationship / Partnership"
    CHILDBIRTH = "Childbirth"
    CAREER_CHANGE = "Career Change"
    RELOCATION = "Relocation"
    EDUCATION = "Education"
    HEALTH_ILLNESS = "Health / Illness"
    BEREAVEMENT = "Bereavement"
    PROPERTY_ASSET = "Property / Asset / Financial"
    COMPETITION_EXAM = "Exam / Competition / Challenge"
    ACHIEVEMENT = "Recognition / Achievement"
    SPIRITUAL = "Spiritual / Pilgrimage"
    OTHER = "Other"


EVENT_TYPE_ALIASES: Dict[str, str] = {
    "marriage": EventType.MARRIAGE.value,
    "relationship": EventType.RELATIONSHIP.value,
    "partnership": EventType.RELATIONSHIP.value,
    "love": EventType.RELATIONSHIP.value,
    "dating": EventType.RELATIONSHIP.value,
    "childbirth": EventType.CHILDBIRTH.value,
    "child": EventType.CHILDBIRTH.value,
    "baby": EventType.CHILDBIRTH.value,
    "career": EventType.CAREER_CHANGE.value,
    "career change": EventType.CAREER_CHANGE.value,
    "job": EventType.CAREER_CHANGE.value,
    "promotion": EventType.CAREER_CHANGE.value,
    "relocation": EventType.RELOCATION.value,
    "move": EventType.RELOCATION.value,
    "travel": EventType.RELOCATION.value,
    "education": EventType.EDUCATION.value,
    "graduation": EventType.EDUCATION.value,
    "degree": EventType.EDUCATION.value,
    "school": EventType.EDUCATION.value,
    "college": EventType.EDUCATION.value,
    "university": EventType.EDUCATION.value,
    "health": EventType.HEALTH_ILLNESS.value,
    "illness": EventType.HEALTH_ILLNESS.value,
    "accident": EventType.HEALTH_ILLNESS.value,
    "injury": EventType.HEALTH_ILLNESS.value,
    "hospitalization": EventType.HEALTH_ILLNESS.value,
    "burn": EventType.HEALTH_ILLNESS.value,
    "bereavement": EventType.BEREAVEMENT.value,
    "death": EventType.BEREAVEMENT.value,
    "loss": EventType.BEREAVEMENT.value,
    "asset": EventType.PROPERTY_ASSET.value,
    "property": EventType.PROPERTY_ASSET.value,
    "financial": EventType.PROPERTY_ASSET.value,
    "wealth": EventType.PROPERTY_ASSET.value,
    "vehicle": EventType.PROPERTY_ASSET.value,
    "purchase": EventType.PROPERTY_ASSET.value,
    "laptop": EventType.PROPERTY_ASSET.value,
    "gadget": EventType.PROPERTY_ASSET.value,
    "car": EventType.PROPERTY_ASSET.value,
    "exam": EventType.COMPETITION_EXAM.value,
    "competition": EventType.COMPETITION_EXAM.value,
    "interview": EventType.COMPETITION_EXAM.value,
    "rejection": EventType.COMPETITION_EXAM.value,
    "contest": EventType.COMPETITION_EXAM.value,
    "challenge": EventType.COMPETITION_EXAM.value,
    "dispute": EventType.COMPETITION_EXAM.value,
    "legal": EventType.COMPETITION_EXAM.value,
    "achievement": EventType.ACHIEVEMENT.value,
    "award": EventType.ACHIEVEMENT.value,
    "recognition": EventType.ACHIEVEMENT.value,
    "honor": EventType.ACHIEVEMENT.value,
    "spiritual": EventType.SPIRITUAL.value,
    "pilgrimage": EventType.SPIRITUAL.value,
    "initiation": EventType.SPIRITUAL.value,
    "other": EventType.OTHER.value,
}


@dataclass
class LifeEvent:
    """Documented life event record for training or held-out validation."""
    event_type: str
    event_date: str  # YYYY-MM-DD
    description: str
    experiment_id: Optional[int] = None
    id: Optional[int] = None
    event_time: Optional[str] = None  # HH:MM or HH:MM:SS (optional)
    is_training: bool = True           # True = Training, False = Held-out Validation
    weight: float = 1.0                # Relative importance weighting
    metadata: Optional[Dict[str, Any]] = None

    def __post_init__(self) -> None:
        """Validate date format and numerical constraints."""
        # Validate date
        try:
            datetime.strptime(self.event_date.strip(), "%Y-%m-%d")
        except ValueError as exc:
            raise ValueError(f"Invalid event_date '{self.event_date}'. Expected 'YYYY-MM-DD'.") from exc

        if self.weight < 0:
            raise ValueError(f"Event weight must be non-negative, got {self.weight}.")

        if not self.description.strip():
            raise ValueError("Event description cannot be empty.")

        # Normalize event type using enum names or aliases
        norm = self.event_type.strip().lower()
        if norm in EVENT_TYPE_ALIASES:
            self.event_type = EVENT_TYPE_ALIASES[norm]
        else:
            matched = False
            for member in EventType:
                if norm == member.value.lower():
                    self.event_type = member.value
                    matched = True
                    break
            if not matched:
                self.event_type = self.event_type.strip()

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "experiment_id": self.experiment_id,
            "event_type": self.event_type,
            "event_date": self.event_date,
            "event_time": self.event_time,
            "description": self.description,
            "is_training": self.is_training,
            "weight": self.weight,
            "metadata": self.metadata or {},
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> LifeEvent:
        return cls(
            id=data.get("id"),
            experiment_id=data.get("experiment_id"),
            event_type=data["event_type"],
            event_date=data["event_date"],
            event_time=data.get("event_time"),
            description=data.get("description", ""),
            is_training=data.get("is_training", True),
            weight=float(data.get("weight", 1.0)),
            metadata=data.get("metadata", {}),
        )
