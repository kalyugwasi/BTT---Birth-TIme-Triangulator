"""Deterministic astrological rule definitions for event correlation.

Implements transparent, reproducible Parashari and divisional rules:
- Marriage (7th house, 7th lord, Venus, D9 7th house)
- Childbirth (5th house, 5th lord, Jupiter, D9 5th house)
- Career Change (10th house, 10th lord, Sun/Saturn, D10 10th house)
- Relocation (9th/12th houses, Moon/Rahu)
- Education (4th/5th houses, Mercury/Jupiter)
- Health / Illness (6th/8th houses, Mars/Saturn)
- Bereavement (2nd/7th/12th marakas, Saturn)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional
from birth_time_research.engine.chart_features import extract_chart_features, get_house_of_sign
from birth_time_research.events.event_schema import EventType, LifeEvent

KENDRAS = {1, 4, 7, 10}
TRIKONAS = {1, 5, 9}
KENDRA_TRIKONA = KENDRAS | TRIKONAS
UPACHAYAS = {3, 6, 10, 11}
DUSTHANAS = {6, 8, 12}


@dataclass
class RuleEvaluationResult:
    """Outcome of evaluating one rule against a candidate chart for an event."""
    rule_id: str
    rule_name: str
    event_type: str
    matched: bool
    score: float
    explanation: str


class AstrologicalRule:
    """Base class for an explicit astrological rule."""

    def __init__(
        self,
        rule_id: str,
        name: str,
        event_type: str,
        weight: float,
        eval_fn: Callable[[Dict[str, Any], LifeEvent], Tuple[bool, str]],
    ):
        self.rule_id = rule_id
        self.name = name
        self.event_type = event_type
        self.weight = weight
        self.eval_fn = eval_fn

    def evaluate(self, chart_data: Dict[str, Any], event: LifeEvent) -> RuleEvaluationResult:
        matched, explanation = self.eval_fn(chart_data, event)
        pts = self.weight if matched else 0.0
        return RuleEvaluationResult(
            rule_id=self.rule_id,
            rule_name=self.name,
            event_type=self.event_type,
            matched=matched,
            score=pts,
            explanation=explanation,
        )


def _get_planet_house(chart_data: Dict[str, Any], planet: str, div: str = "D1") -> Optional[int]:
    """Helper to get house of planet in specified divisional chart."""
    div_charts = chart_data.get("divisional_charts", {})
    div_data = div_charts.get(div, {})
    if "Lagna" not in div_data or planet not in div_data:
        return None
    lagna_sign = div_data["Lagna"][0]
    p_sign = div_data[planet][0]
    return get_house_of_sign(lagna_sign, p_sign)


def _get_house_lord(chart_data: Dict[str, Any], house_num: int) -> Optional[str]:
    """Helper to get lord of house in D1."""
    lagna_sign = chart_data.get("lagna", {}).get("sign")
    if lagna_sign is None:
        return None
    from birth_time_research.engine.chart_features import get_house_lords
    lords = get_house_lords(lagna_sign)
    return lords.get(house_num)


# =========================================================================
# Rule Evaluator Functions
# =========================================================================

# --- Marriage Rules ---
def eval_marriage_7th_lord(chart: Dict[str, Any], event: LifeEvent) -> Tuple[bool, str]:
    lord = _get_house_lord(chart, 7)
    if not lord:
        return False, "Could not determine 7th lord"
    h = _get_planet_house(chart, lord, "D1")
    if h in KENDRA_TRIKONA:
        return True, f"7th lord ({lord}) is auspiciously placed in House {h} (Kendra/Trikona)"
    return False, f"7th lord ({lord}) is in House {h} (not in Kendra/Trikona)"


def eval_marriage_venus_karaka(chart: Dict[str, Any], event: LifeEvent) -> Tuple[bool, str]:
    h = _get_planet_house(chart, "Venus", "D1")
    if h in {1, 4, 7, 10, 5, 9, 2, 11}:
        return True, f"Marriage karaka Venus is well-placed in House {h}"
    return False, f"Venus is placed in House {h}"


def eval_marriage_d9_7th(chart: Dict[str, Any], event: LifeEvent) -> Tuple[bool, str]:
    d9_h = _get_planet_house(chart, "Venus", "D9")
    if d9_h in {1, 4, 7, 10, 5, 9}:
        return True, f"In Navamsa (D9), Venus is in auspicious House {d9_h}"
    return False, f"In Navamsa (D9), Venus is in House {d9_h}"


# --- Childbirth Rules ---
def eval_childbirth_5th_lord(chart: Dict[str, Any], event: LifeEvent) -> Tuple[bool, str]:
    lord = _get_house_lord(chart, 5)
    if not lord:
        return False, "Could not determine 5th lord"
    h = _get_planet_house(chart, lord, "D1")
    if h in KENDRA_TRIKONA:
        return True, f"5th lord ({lord}) is placed in Kendra/Trikona House {h}"
    return False, f"5th lord ({lord}) is in House {h}"


def eval_childbirth_jupiter_karaka(chart: Dict[str, Any], event: LifeEvent) -> Tuple[bool, str]:
    h = _get_planet_house(chart, "Jupiter", "D1")
    if h in {1, 5, 9, 4, 7, 10, 11}:
        return True, f"Putrakaraka Jupiter is favorably placed in House {h}"
    return False, f"Jupiter is in House {h}"


def eval_childbirth_d9_5th(chart: Dict[str, Any], event: LifeEvent) -> Tuple[bool, str]:
    d9_h = _get_planet_house(chart, "Jupiter", "D9")
    if d9_h in {1, 5, 9, 4, 7, 10}:
        return True, f"In Navamsa (D9), Jupiter occupies Kendra/Trikona House {d9_h}"
    return False, f"In Navamsa (D9), Jupiter occupies House {d9_h}"


# --- Career Change Rules ---
def eval_career_10th_lord(chart: Dict[str, Any], event: LifeEvent) -> Tuple[bool, str]:
    lord = _get_house_lord(chart, 10)
    if not lord:
        return False, "Could not determine 10th lord"
    h = _get_planet_house(chart, lord, "D1")
    if h in (KENDRA_TRIKONA | {11}):
        return True, f"10th lord ({lord}) is strongly placed in House {h}"
    return False, f"10th lord ({lord}) is in House {h}"


def eval_career_d10_10th(chart: Dict[str, Any], event: LifeEvent) -> Tuple[bool, str]:
    # Check Sun or Saturn in D10
    h_sun = _get_planet_house(chart, "Sun", "D10")
    h_sat = _get_planet_house(chart, "Saturn", "D10")
    if h_sun in {1, 10, 5, 9, 11} or h_sat in {1, 10, 5, 9, 11}:
        return True, f"In Dasamsa (D10), career significator (Sun H{h_sun} / Saturn H{h_sat}) is prominent"
    return False, f"In Dasamsa (D10), Sun is in H{h_sun}, Saturn in H{h_sat}"


# --- Relocation Rules ---
def eval_relocation_9th_12th(chart: Dict[str, Any], event: LifeEvent) -> Tuple[bool, str]:
    lord_9 = _get_house_lord(chart, 9)
    lord_12 = _get_house_lord(chart, 12)
    h9 = _get_planet_house(chart, lord_9, "D1") if lord_9 else None
    h12 = _get_planet_house(chart, lord_12, "D1") if lord_12 else None
    if h9 in {1, 3, 9, 12} or h12 in {1, 3, 9, 12}:
        return True, f"Travel/relocation lord (9th lord {lord_9} in H{h9}, 12th lord {lord_12} in H{h12}) active"
    return False, f"9th lord is in H{h9}, 12th lord in H{h12}"


def eval_relocation_moon_rahu(chart: Dict[str, Any], event: LifeEvent) -> Tuple[bool, str]:
    h_moon = _get_planet_house(chart, "Moon", "D1")
    h_rahu = _get_planet_house(chart, "Rahu", "D1")
    if h_moon in {3, 9, 12} or h_rahu in {3, 9, 12}:
        return True, f"Movement planets active: Moon in H{h_moon}, Rahu in H{h_rahu}"
    return False, f"Moon in H{h_moon}, Rahu in H{h_rahu}"


def eval_relocation_d9(chart: Dict[str, Any], event: LifeEvent) -> Tuple[bool, str]:
    """Navamsa (D9) Moon or Rahu in mobility house (3/9/12)."""
    h_moon = _get_planet_house(chart, "Moon", "D9")
    h_rahu = _get_planet_house(chart, "Rahu", "D9")
    if h_moon in {3, 9, 12} or h_rahu in {3, 9, 12}:
        return True, f"In Navamsa (D9), travel indicator active (Moon in H{h_moon}, Rahu in H{h_rahu})"
    return False, f"In Navamsa (D9), Moon in H{h_moon}, Rahu in H{h_rahu}"


# --- Education Rules ---
def eval_education_4th_5th(chart: Dict[str, Any], event: LifeEvent) -> Tuple[bool, str]:
    l4 = _get_house_lord(chart, 4)
    l5 = _get_house_lord(chart, 5)
    h4 = _get_planet_house(chart, l4, "D1") if l4 else None
    h5 = _get_planet_house(chart, l5, "D1") if l5 else None
    if h4 in KENDRA_TRIKONA or h5 in KENDRA_TRIKONA:
        return True, f"Education lords (4th lord {l4} in H{h4}, 5th lord {l5} in H{h5}) favorably placed"
    return False, f"4th lord in H{h4}, 5th lord in H{h5}"


def eval_education_mercury_jupiter(chart: Dict[str, Any], event: LifeEvent) -> Tuple[bool, str]:
    h_merc = _get_planet_house(chart, "Mercury", "D1")
    h_jup = _get_planet_house(chart, "Jupiter", "D1")
    if h_merc in {1, 4, 5, 9, 10} or h_jup in {1, 4, 5, 9, 10}:
        return True, f"Intellectual karaka active: Mercury in H{h_merc}, Jupiter in H{h_jup}"
    return False, f"Mercury in H{h_merc}, Jupiter in H{h_jup}"


def eval_education_d9(chart: Dict[str, Any], event: LifeEvent) -> Tuple[bool, str]:
    """Navamsa (D9) Mercury or Jupiter in Kendra or Trikona."""
    h_merc = _get_planet_house(chart, "Mercury", "D9")
    h_jup = _get_planet_house(chart, "Jupiter", "D9")
    if h_merc in KENDRA_TRIKONA or h_jup in KENDRA_TRIKONA:
        return True, f"In Navamsa (D9), intellectual karaka favorably placed (Mercury in H{h_merc}, Jupiter in H{h_jup})"
    return False, f"In Navamsa (D9), Mercury in H{h_merc}, Jupiter in H{h_jup}"


# --- Health / Illness Rules ---
def eval_health_6th_8th(chart: Dict[str, Any], event: LifeEvent) -> Tuple[bool, str]:
    l6 = _get_house_lord(chart, 6)
    l8 = _get_house_lord(chart, 8)
    h6 = _get_planet_house(chart, l6, "D1") if l6 else None
    h8 = _get_planet_house(chart, l8, "D1") if l8 else None
    if h6 in {1, 6, 8, 12} or h8 in {1, 6, 8, 12}:
        return True, f"Disease/crisis indicator active: 6th lord ({l6}) in H{h6}, 8th lord ({l8}) in H{h8}"
    return False, f"6th lord in H{h6}, 8th lord in H{h8}"


def eval_health_d9_d60(chart: Dict[str, Any], event: LifeEvent) -> Tuple[bool, str]:
    """Navamsa (D9) or Shashtyamsa (D60) acute injury / affliction indicator (Mars in Dusthana or Lagna)."""
    h_mars_d9 = _get_planet_house(chart, "Mars", "D9")
    h_mars_d60 = _get_planet_house(chart, "Mars", "D60")
    if h_mars_d9 in {1, 6, 8, 12} or h_mars_d60 in {1, 6, 8, 12}:
        return True, f"Divisional chart injury signature active (Mars in D9 H{h_mars_d9}, D60 H{h_mars_d60})"
    return False, f"Mars in D9 H{h_mars_d9}, D60 H{h_mars_d60}"


# --- Bereavement Rules ---
def eval_bereavement_maraka(chart: Dict[str, Any], event: LifeEvent) -> Tuple[bool, str]:
    l2 = _get_house_lord(chart, 2)
    l7 = _get_house_lord(chart, 7)
    h_sat = _get_planet_house(chart, "Saturn", "D1")
    if h_sat in {2, 7, 8, 12} or l2 in {"Saturn", "Mars"} or l7 in {"Saturn", "Mars"}:
        return True, f"Maraka / grief signature present (Saturn in H{h_sat})"
    return False, f"Saturn is in H{h_sat}"


# --- Property / Asset / Financial Rules ---
def eval_asset_4th_lord(chart: Dict[str, Any], event: LifeEvent) -> Tuple[bool, str]:
    """4th lord (Vehicles, fixed assets, comforts, computer/gadget) in auspicious house."""
    l4 = _get_house_lord(chart, 4)
    h4 = _get_planet_house(chart, l4, "D1") if l4 else None
    if h4 in {1, 4, 5, 7, 9, 10, 11, 2}:
        return True, f"Asset / Vehicle lord (4th lord {l4}) well-placed in House {h4}"
    return False, f"4th lord ({l4}) is in House {h4}"


def eval_asset_2nd_11th(chart: Dict[str, Any], event: LifeEvent) -> Tuple[bool, str]:
    """2nd lord (wealth/Dhana) or 11th lord (gains/Labha) in Dhana/Kendra/Trikona."""
    l2 = _get_house_lord(chart, 2)
    l11 = _get_house_lord(chart, 11)
    h2 = _get_planet_house(chart, l2, "D1") if l2 else None
    h11 = _get_planet_house(chart, l11, "D1") if l11 else None
    if h2 in {1, 2, 4, 5, 7, 9, 10, 11} or h11 in {1, 2, 4, 5, 7, 9, 10, 11}:
        return True, f"Financial acquisition signature active (2nd lord in H{h2}, 11th lord in H{h11})"
    return False, f"2nd lord in H{h2}, 11th lord in H{h11}"


def eval_asset_d9_4th_11th(chart: Dict[str, Any], event: LifeEvent) -> Tuple[bool, str]:
    """In Navamsa (D9), Venus or 4th/11th house auspicious for material happiness."""
    h_ven = _get_planet_house(chart, "Venus", "D9")
    h_jup = _get_planet_house(chart, "Jupiter", "D9")
    if h_ven in KENDRA_TRIKONA or h_jup in KENDRA_TRIKONA:
        return True, f"In Navamsa (D9), material/wealth karaka favorable (Venus in H{h_ven}, Jupiter in H{h_jup})"
    return False, f"In Navamsa (D9), Venus in H{h_ven}, Jupiter in H{h_jup}"


# --- Exam / Competition / Challenge Rules ---
def eval_competition_6th_lord(chart: Dict[str, Any], event: LifeEvent) -> Tuple[bool, str]:
    """6th lord (competitions, tests, struggles) in Upachaya (3, 6, 10, 11) or Kendra/Trikona."""
    l6 = _get_house_lord(chart, 6)
    h6 = _get_planet_house(chart, l6, "D1") if l6 else None
    h_mars = _get_planet_house(chart, "Mars", "D1")
    if h6 in {1, 3, 6, 10, 11} or h_mars in {1, 3, 6, 10, 11}:
        return True, f"Competitive struggle / challenge indicator (6th lord {l6} in H{h6}, Mars in H{h_mars})"
    return False, f"6th lord in H{h6}, Mars in H{h_mars}"


def eval_competition_10th_3rd(chart: Dict[str, Any], event: LifeEvent) -> Tuple[bool, str]:
    """10th lord (career trial) or 3rd lord (courage/initiative) active."""
    l10 = _get_house_lord(chart, 10)
    l3 = _get_house_lord(chart, 3)
    h10 = _get_planet_house(chart, l10, "D1") if l10 else None
    h3 = _get_planet_house(chart, l3, "D1") if l3 else None
    if h10 in KENDRA_TRIKONA or h3 in {3, 6, 10, 11}:
        return True, f"Professional effort / interview drive active (10th lord in H{h10}, 3rd lord in H{h3})"
    return False, f"10th lord in H{h10}, 3rd lord in H{h3}"


def eval_competition_d9_6th_10th(chart: Dict[str, Any], event: LifeEvent) -> Tuple[bool, str]:
    """In Navamsa (D9), Mars or Saturn in Upachaya or Kendra."""
    h_mars = _get_planet_house(chart, "Mars", "D9")
    h_sat = _get_planet_house(chart, "Saturn", "D9")
    if h_mars in {1, 3, 6, 10, 11} or h_sat in {1, 3, 6, 10, 11}:
        return True, f"In Navamsa (D9), competitive resilience present (Mars in H{h_mars}, Saturn in H{h_sat})"
    return False, f"In Navamsa (D9), Mars in H{h_mars}, Saturn in H{h_sat}"


# --- Recognition / Achievement Rules ---
def eval_achieve_10th_11th(chart: Dict[str, Any], event: LifeEvent) -> Tuple[bool, str]:
    """10th lord (fame/reputation) or 11th lord (desire fulfilled) in Kendra/Trikona."""
    l10 = _get_house_lord(chart, 10)
    l11 = _get_house_lord(chart, 11)
    h10 = _get_planet_house(chart, l10, "D1") if l10 else None
    h11 = _get_planet_house(chart, l11, "D1") if l11 else None
    if h10 in KENDRA_TRIKONA or h11 in KENDRA_TRIKONA:
        return True, f"Fame / recognition lords strongly placed (10th lord in H{h10}, 11th lord in H{h11})"
    return False, f"10th lord in H{h10}, 11th lord in H{h11}"


def eval_achieve_sun_jupiter(chart: Dict[str, Any], event: LifeEvent) -> Tuple[bool, str]:
    """Sun (authority/glory) or Jupiter (dignity) in auspicious house."""
    h_sun = _get_planet_house(chart, "Sun", "D1")
    h_jup = _get_planet_house(chart, "Jupiter", "D1")
    if h_sun in {1, 5, 9, 10, 11} or h_jup in {1, 4, 5, 9, 10, 11}:
        return True, f"Royal karakas active: Sun in H{h_sun}, Jupiter in H{h_jup}"
    return False, f"Sun in H{h_sun}, Jupiter in H{h_jup}"


# --- Spiritual / Pilgrimage Rules ---
def eval_spiritual_9th_12th(chart: Dict[str, Any], event: LifeEvent) -> Tuple[bool, str]:
    """9th lord (Dharma/guru/pilgrimage) or 12th lord (Moksha/retreat) in 1, 5, 9, 12."""
    l9 = _get_house_lord(chart, 9)
    l12 = _get_house_lord(chart, 12)
    h9 = _get_planet_house(chart, l9, "D1") if l9 else None
    h12 = _get_planet_house(chart, l12, "D1") if l12 else None
    if h9 in {1, 5, 9, 12} or h12 in {1, 5, 9, 12}:
        return True, f"Spiritual / pilgrimage alignment (9th lord in H{h9}, 12th lord in H{h12})"
    return False, f"9th lord in H{h9}, 12th lord in H{h12}"


def eval_spiritual_jupiter_ketu(chart: Dict[str, Any], event: LifeEvent) -> Tuple[bool, str]:
    """Jupiter or Ketu (Moksha karaka) in 9th or 12th house in D1 or D9."""
    h_jup = _get_planet_house(chart, "Jupiter", "D1")
    h_ketu = _get_planet_house(chart, "Ketu", "D1")
    h_ketu_d9 = _get_planet_house(chart, "Ketu", "D9")
    if h_jup in {9, 12} or h_ketu in {9, 12} or h_ketu_d9 in {9, 12}:
        return True, f"Mokshakaraka active: Jupiter in H{h_jup}, Ketu in D1 H{h_ketu}, D9 H{h_ketu_d9}"
    return False, f"Jupiter in H{h_jup}, Ketu in D1 H{h_ketu}, D9 H{h_ketu_d9}"


# Default rule registry
DEFAULT_RULES: List[AstrologicalRule] = [
    # Marriage & Relationship / Partnership
    AstrologicalRule("MARR_7TH_LORD", "7th Lord in Kendra or Trikona", EventType.MARRIAGE.value, 1.5, eval_marriage_7th_lord),
    AstrologicalRule("MARR_VENUS_KARAKA", "Karaka Venus in Favorable House", EventType.MARRIAGE.value, 1.0, eval_marriage_venus_karaka),
    AstrologicalRule("MARR_D9_7TH", "Navamsa (D9) Marriage Indicator", EventType.MARRIAGE.value, 1.5, eval_marriage_d9_7th),

    AstrologicalRule("REL_7TH_5TH", "Relationship Lord (5th/7th) in Kendra/Trikona", EventType.RELATIONSHIP.value, 1.5, eval_marriage_7th_lord),
    AstrologicalRule("REL_VENUS", "Karaka Venus in Favorable House", EventType.RELATIONSHIP.value, 1.0, eval_marriage_venus_karaka),
    AstrologicalRule("REL_D9_7TH", "Navamsa (D9) Partnership Alignment", EventType.RELATIONSHIP.value, 1.5, eval_marriage_d9_7th),

    # Childbirth
    AstrologicalRule("CHILD_5TH_LORD", "5th Lord in Kendra or Trikona", EventType.CHILDBIRTH.value, 1.5, eval_childbirth_5th_lord),
    AstrologicalRule("CHILD_JUPITER", "Putrakaraka Jupiter in Auspicious House", EventType.CHILDBIRTH.value, 1.0, eval_childbirth_jupiter_karaka),
    AstrologicalRule("CHILD_D9_5TH", "Navamsa (D9) 5th House Strength", EventType.CHILDBIRTH.value, 1.5, eval_childbirth_d9_5th),

    # Career Change
    AstrologicalRule("CAREER_10TH_LORD", "10th Lord Strongly Placed", EventType.CAREER_CHANGE.value, 1.5, eval_career_10th_lord),
    AstrologicalRule("CAREER_D10_10TH", "Dasamsa (D10) Professional Significance", EventType.CAREER_CHANGE.value, 1.5, eval_career_d10_10th),

    # Relocation
    AstrologicalRule("RELOC_9TH_12TH", "9th or 12th Lord of Distance Active", EventType.RELOCATION.value, 1.5, eval_relocation_9th_12th),
    AstrologicalRule("RELOC_MOON_RAHU", "Moon or Rahu in Mobility House (3/9/12)", EventType.RELOCATION.value, 1.0, eval_relocation_moon_rahu),
    AstrologicalRule("RELOC_D9_MOBILITY", "Navamsa (D9) Mobility Indicator", EventType.RELOCATION.value, 1.0, eval_relocation_d9),

    # Education
    AstrologicalRule("EDU_4TH_5TH", "Education Lords (4th/5th) in Kendra/Trikona", EventType.EDUCATION.value, 1.5, eval_education_4th_5th),
    AstrologicalRule("EDU_MERCURY_JUPITER", "Intellectual Karakas (Mercury/Jupiter) Active", EventType.EDUCATION.value, 1.0, eval_education_mercury_jupiter),
    AstrologicalRule("EDU_D9_INTELLECT", "Navamsa (D9) Intellectual Strength", EventType.EDUCATION.value, 1.0, eval_education_d9),

    # Health / Illness
    AstrologicalRule("HEALTH_6TH_8TH", "6th or 8th Lord in Dusthana or Lagna", EventType.HEALTH_ILLNESS.value, 1.5, eval_health_6th_8th),
    AstrologicalRule("HEALTH_D9_D60", "Divisional (D9/D60) Injury / Crisis Signature", EventType.HEALTH_ILLNESS.value, 1.0, eval_health_d9_d60),

    # Bereavement
    AstrologicalRule("BEREAVE_MARAKA", "Saturn / Maraka House Alignment", EventType.BEREAVEMENT.value, 1.5, eval_bereavement_maraka),

    # Property / Asset / Financial
    AstrologicalRule("ASSET_4TH_LORD", "Vehicle / Property / Comfort Lord (4th) Favorable", EventType.PROPERTY_ASSET.value, 1.5, eval_asset_4th_lord),
    AstrologicalRule("ASSET_2ND_11TH", "Wealth / Gains Lords (2nd/11th) Active", EventType.PROPERTY_ASSET.value, 1.0, eval_asset_2nd_11th),
    AstrologicalRule("ASSET_D9", "Navamsa (D9) Material Prosperity Signature", EventType.PROPERTY_ASSET.value, 1.0, eval_asset_d9_4th_11th),

    # Exam / Competition / Challenge
    AstrologicalRule("COMP_6TH_LORD", "Competitive Drive / 6th Lord Active", EventType.COMPETITION_EXAM.value, 1.5, eval_competition_6th_lord),
    AstrologicalRule("COMP_10TH_3RD", "Career Effort / Initiative Lord (10th/3rd)", EventType.COMPETITION_EXAM.value, 1.0, eval_competition_10th_3rd),
    AstrologicalRule("COMP_D9", "Navamsa (D9) Competitive Resilience", EventType.COMPETITION_EXAM.value, 1.0, eval_competition_d9_6th_10th),

    # Recognition / Achievement
    AstrologicalRule("ACHIEVE_10TH_11TH", "Fame & Achievement Lords (10th/11th)", EventType.ACHIEVEMENT.value, 1.5, eval_achieve_10th_11th),
    AstrologicalRule("ACHIEVE_SUN_JUPITER", "Royal Karakas Sun/Jupiter Active", EventType.ACHIEVEMENT.value, 1.0, eval_achieve_sun_jupiter),

    # Spiritual / Pilgrimage
    AstrologicalRule("SPIRIT_9TH_12TH", "Dharma / Moksha Lords (9th/12th) Active", EventType.SPIRITUAL.value, 1.5, eval_spiritual_9th_12th),
    AstrologicalRule("SPIRIT_KETU_JUPITER", "Mokshakaraka Ketu / Jupiter Alignment", EventType.SPIRITUAL.value, 1.0, eval_spiritual_jupiter_ketu),
]


def get_rules_for_event(event_type: str, rules: Optional[List[AstrologicalRule]] = None) -> List[AstrologicalRule]:
    """Retrieve all active rules matching a given event type."""
    active_rules = rules or DEFAULT_RULES
    target = event_type.strip().lower()
    return [r for r in active_rules if r.event_type.strip().lower() == target]
