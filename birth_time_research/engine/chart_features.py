"""Astrological feature extraction module.

Extracts deterministic astrological features from CandidateChart objects:
- Whole-sign house positions from Lagna (1-12)
- House ownership and house lords
- Planetary placements in houses
- Conjunctions
- Parashari planetary aspects (Graha Drishti)
- Divisional chart placements
"""

from __future__ import annotations

from typing import Any, Dict, List, Set, Tuple
from birth_time_research.engine.chart_generator import CandidateChart, SIGN_NAMES

# Parashari Sign Rulers (0=Aries .. 11=Pisces)
SIGN_RULERS = {
    0: "Mars",       # Aries
    1: "Venus",      # Taurus
    2: "Mercury",    # Gemini
    3: "Moon",       # Cancer
    4: "Sun",        # Leo
    5: "Mercury",    # Virgo
    6: "Venus",      # Libra
    7: "Mars",       # Scorpio
    8: "Jupiter",    # Sagittarius
    9: "Saturn",     # Capricorn
    10: "Saturn",    # Aquarius
    11: "Jupiter",   # Pisces
}

# Special aspects (offset in signs: 0 = same house, 6 = 7th house, etc.)
SPECIAL_ASPECTS: Dict[str, List[int]] = {
    "Mars": [3, 6, 7],         # 4th, 7th, 8th
    "Jupiter": [4, 6, 8],      # 5th, 7th, 9th
    "Saturn": [2, 6, 9],       # 3rd, 7th, 10th
    "Rahu": [4, 6, 8],         # 5th, 7th, 9th
    "Ketu": [4, 6, 8],         # 5th, 7th, 9th
}
DEFAULT_ASPECT = [6]           # 7th house full aspect for all other planets


def get_house_of_sign(lagna_sign: int, target_sign: int) -> int:
    """Calculate 1-based whole-sign house number of target_sign relative to lagna_sign.

    Args:
        lagna_sign: Lagna sign index (0-11).
        target_sign: Sign index (0-11).

    Returns:
        House number from 1 to 12.
    """
    return ((target_sign - lagna_sign) % 12) + 1


def get_sign_of_house(lagna_sign: int, house_number: int) -> int:
    """Calculate sign index for a given house relative to lagna_sign.

    Args:
        lagna_sign: Lagna sign index (0-11).
        house_number: House number from 1 to 12.

    Returns:
        Sign index from 0 to 11.
    """
    if not (1 <= house_number <= 12):
        raise ValueError(f"House number must be between 1 and 12, got {house_number}.")
    return (lagna_sign + (house_number - 1)) % 12


def get_house_lords(lagna_sign: int) -> Dict[int, str]:
    """Return the planetary lord of each house (1 to 12) for a given Lagna.

    Args:
        lagna_sign: Lagna sign index (0-11).

    Returns:
        Mapping of house_number (1..12) to ruler planet name.
    """
    lords = {}
    for h in range(1, 13):
        sign = get_sign_of_house(lagna_sign, h)
        lords[h] = SIGN_RULERS[sign]
    return lords


def get_planets_in_houses(
    chart: CandidateChart,
    divisional: str = "D1",
) -> Dict[int, List[str]]:
    """Determine which planets occupy each house (1 to 12) in the specified divisional chart.

    Args:
        chart: CandidateChart instance.
        divisional: Divisional chart key ('D1', 'D9', or 'D10').

    Returns:
        Dictionary mapping house number (1..12) to list of planet names.
    """
    div_data = chart.divisional_charts.get(divisional)
    if not div_data or "Lagna" not in div_data:
        raise ValueError(f"Divisional chart '{divisional}' not available or missing Lagna.")

    lagna_sign = div_data["Lagna"][0]
    houses: Dict[int, List[str]] = {h: [] for h in range(1, 13)}

    for p_name, (p_sign, _) in div_data.items():
        if p_name == "Lagna":
            continue
        h = get_house_of_sign(lagna_sign, p_sign)
        houses[h].append(p_name)

    return houses


def get_conjunctions(
    chart: CandidateChart,
    divisional: str = "D1",
) -> Dict[int, List[str]]:
    """Find planets co-occupying the same sign in a divisional chart.

    Args:
        chart: CandidateChart instance.
        divisional: Divisional chart key ('D1', 'D9', or 'D10').

    Returns:
        Dictionary mapping sign index (0..11) to list of 2 or more conjunct planets.
    """
    div_data = chart.divisional_charts.get(divisional, {})
    sign_groups: Dict[int, List[str]] = {s: [] for s in range(12)}

    for p_name, (p_sign, _) in div_data.items():
        if p_name != "Lagna":
            sign_groups[p_sign].append(p_name)

    return {sign: planets for sign, planets in sign_groups.items() if len(planets) > 1}


def get_planetary_aspects(
    chart: CandidateChart,
    divisional: str = "D1",
) -> Dict[str, List[int]]:
    """Calculate the houses (1 to 12) aspected by each planet under Parashari rules.

    Args:
        chart: CandidateChart instance.
        divisional: Divisional chart key.

    Returns:
        Dictionary mapping planet name to list of aspected house numbers (1..12).
    """
    div_data = chart.divisional_charts.get(divisional, {})
    if "Lagna" not in div_data:
        raise ValueError(f"Divisional chart '{divisional}' missing Lagna.")

    lagna_sign = div_data["Lagna"][0]
    aspects: Dict[str, List[int]] = {}

    for p_name, (p_sign, _) in div_data.items():
        if p_name == "Lagna":
            continue
        p_house = get_house_of_sign(lagna_sign, p_sign)
        offsets = SPECIAL_ASPECTS.get(p_name, DEFAULT_ASPECT)
        aspected_houses = []
        for offset in offsets:
            aspected_h = ((p_house - 1 + offset) % 12) + 1
            aspected_houses.append(aspected_h)
        aspects[p_name] = sorted(aspected_houses)

    return aspects


def extract_chart_features(chart: CandidateChart) -> Dict[str, Any]:
    """Extract a comprehensive feature dictionary from a CandidateChart.

    Used by downstream scoring engines in Phase 4.

    Args:
        chart: CandidateChart instance.

    Returns:
        Structured dictionary of chart features.
    """
    lagna_sign = chart.lagna.sign
    house_lords = get_house_lords(lagna_sign)
    d1_houses = get_planets_in_houses(chart, "D1")
    d9_houses = get_planets_in_houses(chart, "D9")
    d60_houses = get_planets_in_houses(chart, "D60") if "D60" in chart.divisional_charts else {}
    d10_houses = get_planets_in_houses(chart, "D10") if "D10" in chart.divisional_charts else {}
    d1_aspects = get_planetary_aspects(chart, "D1")
    d1_conjunctions = get_conjunctions(chart, "D1")

    # Mapping of planet -> its house in D1, D9, D60, D10
    planet_house_map: Dict[str, Dict[str, Any]] = {}
    for p_name, p_pos in chart.planets.items():
        entry: Dict[str, Any] = {
            "D1": get_house_of_sign(lagna_sign, p_pos.sign),
            "D9": get_house_of_sign(chart.divisional_charts["D9"]["Lagna"][0], chart.divisional_charts["D9"][p_name][0]),
            "is_retrograde": p_pos.is_retrograde,
        }
        if "D60" in chart.divisional_charts and "Lagna" in chart.divisional_charts["D60"]:
            entry["D60"] = get_house_of_sign(chart.divisional_charts["D60"]["Lagna"][0], chart.divisional_charts["D60"][p_name][0])
        if "D10" in chart.divisional_charts and "Lagna" in chart.divisional_charts["D10"]:
            entry["D10"] = get_house_of_sign(chart.divisional_charts["D10"]["Lagna"][0], chart.divisional_charts["D10"][p_name][0])

        planet_house_map[p_name] = entry

    return {
        "candidate_id": chart.candidate_id,
        "local_timestamp": chart.local_timestamp,
        "utc_timestamp": chart.utc_timestamp,
        "birth_time_local": chart.birth_time_local,
        "lagna_sign": lagna_sign,
        "lagna_sign_name": chart.lagna.sign_name,
        "lagna_nakshatra": chart.lagna.nakshatra,
        "lagna_pada": chart.lagna.pada,
        "house_lords": house_lords,
        "d1_houses": d1_houses,
        "d9_houses": d9_houses,
        "d60_houses": d60_houses,
        "d10_houses": d10_houses,
        "d1_aspects": d1_aspects,
        "d1_conjunctions": d1_conjunctions,
        "planet_placements": planet_house_map,
    }
