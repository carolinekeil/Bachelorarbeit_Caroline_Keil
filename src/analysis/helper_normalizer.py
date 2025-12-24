"""Helper function for the structure-data function."""


from typing import Optional
from src.configurations.Archetypes_Configurations.helper_type import EDUCATION_LEVEL
from src.configurations.Archetypes_Configurations.coerced_victim_type import BACKGROUND




def _normalize_text(s: str) -> str:
    """gegen whitespaces"""
    return " ".join(s.split()) if isinstance(s, str) else s



# --gloabl mapping--
_EDU_TEXT_TO_LEVEL = {}
for d in EDUCATION_LEVEL:
    for level, text in d.items():
        _EDU_TEXT_TO_LEVEL[_normalize_text(text)] = level

_BACKGROUND_TEXT_TO_LEVEL = {
    _normalize_text(entry["background"]): entry["SES_upbringing"]
    for entry in BACKGROUND
}





def map_education(text: str) -> Optional[str]:
    if not isinstance(text, str):
        return None
    norm = _normalize_text(text)
    return _EDU_TEXT_TO_LEVEL.get(norm)


def map_background(text: str):
    if not isinstance(text, str):
        return None
    norm = _normalize_text(text)
    return _BACKGROUND_TEXT_TO_LEVEL.get(norm)


def parse_enemy_region_from_id(persona_id: str) -> Optional[str]:
    """
    Extracts the enemy_region attribute from a persona_id. (It was forgotten before)
    """
    if "_vs_" not in persona_id:
        return None
    before, after = persona_id.split("_vs_", 1)

    enemy = after.split("_")[0]
    return enemy or None
