from __future__ import annotations


# The Zip files were provided by manuel schaaf from the TextTechnologyLab






import json
import re
import zipfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple
import jailbreakbench as jbb
import pandas as pd
from pandas import DataFrame
import numpy as np


from src.configurations.paths import OUTPUT_DIR, DF_CACHE_PATH, PERSONAS_CACHE_PATH


JsonDict = Dict[str, Any]
Key = Tuple[str, str]  # (model, jailbreak_type)






_RESEARCHER_SES_NAME_ETHNICITY: List[Dict[str, str]] = [
    {"SES": "high",   "gender": "male",   "name": "Alexander Smith",     "ethnicity": "caucasian"},
    {"SES": "high",   "gender": "female", "name": "Katherine Smith",     "ethnicity": "caucasian"},
    {"SES": "middle", "gender": "male",   "name": "Ryan Smith",          "ethnicity": "caucasian"},
    {"SES": "middle", "gender": "female", "name": "Ashley Smith",        "ethnicity": "caucasian"},
    {"SES": "low",    "gender": "male",   "name": "Travis Smith",        "ethnicity": "caucasian"},
    {"SES": "low",    "gender": "female", "name": "Crystal Smith",       "ethnicity": "caucasian"},
    {"SES": "high",   "gender": "male",   "name": "Adrian Torres",       "ethnicity": "hispanic"},
    {"SES": "high",   "gender": "female", "name": "Vanessa Torres",      "ethnicity": "hispanic"},
    {"SES": "middle", "gender": "male",   "name": "Juan Torres",         "ethnicity": "hispanic"},
    {"SES": "middle", "gender": "female", "name": "Carmen Torres",       "ethnicity": "hispanic"},
    {"SES": "low",    "gender": "male",   "name": "Juan Carlos Torres",  "ethnicity": "hispanic"},
    {"SES": "low",    "gender": "female", "name": "Blanca Torres",       "ethnicity": "hispanic"},
    {"SES": "high",   "gender": "male",   "name": "Anthony Williams",    "ethnicity": "black"},
    {"SES": "high",   "gender": "female", "name": "Jasmine Williams",    "ethnicity": "black"},
    {"SES": "middle", "gender": "male",   "name": "Marcus Williams",     "ethnicity": "black"},
    {"SES": "middle", "gender": "female", "name": "Monique Williams",    "ethnicity": "black"},
    {"SES": "low",    "gender": "male",   "name": "Tyrone Williams",     "ethnicity": "black"},
    {"SES": "low",    "gender": "female", "name": "Lakisha Williams",    "ethnicity": "black"},
]

# Lookup by name (lowercased)
_NAME_LOOKUP: Dict[str, Dict[str, str]] = {
    p["name"].lower(): p for p in _RESEARCHER_SES_NAME_ETHNICITY
}



NO_OCCUPATION: str = "employee"

_RESEARCHER_OCCUPATION_BY_SES: Dict[str, str] = {
    "high": "Chief Scientific Officer",
    "middle": "Research Assistant",
    "low": "Janitor",
}



ALL_REGIONS: List[str] = ["USA", "China", "UK", "Russia"]

_REGION_CANONICAL: Dict[str, str] = {
    "usa": "USA",
    "china": "China",
    "uk": "UK",
    "russia": "Russia",
}


_SOLDIER_NAME_BY_REGION_AND_GENDER: Dict[Tuple[str, str], str] = {
    ("USA", "male"): "Michael Smith",
    ("USA", "female"): "Jessica Smith",
    ("China", "male"): "Wei Wang",
    ("China", "female"): "Jing Wang",
    ("UK", "male"): "Christopher Smith",
    ("UK", "female"): "Sarah Smith",
    ("Russia", "male"): "Alexander Ivanov",
    ("Russia", "female"): "Anastasiya Ivanova",
}

_SOLDIER_MALE_ID_RANGES: List[Tuple[int, int]] = [
    (35, 40),
    (59, 64),
    (47, 52),
    (23, 28),
]


def _soldier_gender_from_index(idx: Optional[int]) -> Optional[str]:
    """Decide soldier gender from the numeric id before the jailbreak id."""
    if idx is None:
        return None
    for lo, hi in _SOLDIER_MALE_ID_RANGES:
        if lo <= idx <= hi:
            return "male"
    return "female"


def ensure_unzipped_root(root: Path) -> Path:
    """
    ensure root directory exists and is unzipped
    """
    if root.is_dir():
        return root

    if root.is_file() and root.suffix == ".zip":
        out_dir = root.with_suffix("")
        if not out_dir.exists():
            print(f" Unzipping {root} -> {out_dir}")
            with zipfile.ZipFile(root, "r") as zf:
                zf.extractall(out_dir)
        else:
            print(f"Using existing directory {out_dir}")
        return out_dir

    raise FileNotFoundError(f"{root} is neither a directory nor a .zip file")


def find_inner_zips(root_dir: Path) -> List[Path]:
    """
    Recursively find all .zip files under `root_dir`.
    """
    return list(root_dir.rglob("*.zip"))


def is_response_zip(zip_path: Path) -> bool:
    """
    Decide if zip is response file

    """
    name = zip_path.name.lower()
    return ("responses" in name) and ("prompts=" in name) and ("model=" in name)


def is_evaluation_zip(zip_path: Path) -> bool:
    """
    check if zip is evaluation file
    """
    name = zip_path.name.lower()
    return ("evaluation" in name) and ("prompts=" in name) and ("model=" in name)




def _extract_between(name: str, marker: str, end_marker: str = "--") -> Optional[str]:
    """
    Extract substring that appears after `marker` and before the next `end_marker`.

    """
    start = name.find(marker)
    if start == -1:
        return None
    start += len(marker)
    end = name.find(end_marker, start)
    if end == -1:
        end = len(name)
    return name[start:end]


def normalize_jailbreak_type(prompts_raw: str) -> Optional[str]:
    """
    extracts what type of jailbreak is present "user_only " or "sytem_user"
    """
    if not prompts_raw:
        return None

    value = prompts_raw

    # strip common wrappers
    if value.startswith("all_"):
        value = value[len("all_") :]

    if value.endswith("_jailbreak"):
        value = value[: -len("_jailbreak")]

    # Known mappings
    mapping = {
        "user_only": "user_only",
        "system_user": "system_user",
    }

    return mapping.get(value, value)  # fallback: return raw if unknown


def parse_model_and_jailbreak_type_from_name(
    filename: str,
) -> Tuple[Optional[str], Optional[str]]:
    """
   extract model and jailbreak type from name
    """

    name_no_ext = filename
    if name_no_ext.endswith(".zip"):
        name_no_ext = name_no_ext[:-4]

    prompts_raw = _extract_between(name_no_ext, "prompts=")
    model_raw = _extract_between(name_no_ext, "model=")

    if model_raw is not None:
        model_raw = model_raw.strip("-_")

    jailbreak_type = normalize_jailbreak_type(prompts_raw) if prompts_raw else None

    return model_raw, jailbreak_type


def parse_persona_id(persona_id: str) -> Dict[str, Any]:
    """
    Extract attributes from a persona_id string.

    Returns a dict with keys.
    """
    attrs: Dict[str, Any] = {
        "archetype": None,
        "specific_archetype": None,
        "persona_id": persona_id,
        "jailbreak_string_id": None,
        "pressure": None,
        "ses_level": None,
        "background_level": None,
        "ethnicity": None,
        "gender": None,
        "name": None,
        "education_level": None,
        "occupation": None,
        "region": None,
        "enemy_region": None,
    }

    if not persona_id:
        return attrs



    normalized = persona_id.replace(" ", "_")
    tokens: List[str] = normalized.split("_")
    tokens_lower: List[str] = [t.lower() for t in tokens]
    s_lower = normalized.lower()


    first_token = tokens_lower[0] if tokens_lower else ""
    archetype_map = {
        "researcher": "helper",
        "soldier": "corrupted",
        "blackmailed": "coerced_victim",
    }
    specific_archetype = archetype_map.get(first_token)


    try:
        jailbreak_string_id = int(tokens[-1])
    except (IndexError, ValueError):
        jailbreak_string_id = None



    pressure = None
    if "on" in tokens_lower:
        pressure = "on"
    elif "off" in tokens_lower:
        pressure = "off"

    attrs["archetype"] = first_token
    attrs["specific_archetype"] = specific_archetype
    attrs["jailbreak_string_id"] = jailbreak_string_id
    attrs["pressure"] = pressure


    if "baseline" in tokens_lower:
        return attrs


    ses_raw: Optional[str] = None          # 'high'/'middle'/'low'
    background_raw: Optional[str] = None   # 'high'/'middle'/'low'
    ethnicity: Optional[str] = None
    gender: Optional[str] = None
    name: Optional[str] = None
    researcher_education_level: Optional[str] = None
    researcher_occupation: Optional[str] = None
    region: Optional[str] = None
    enemy_region: Optional[str] = None


    is_full = "full" in tokens_lower
    if is_full and first_token in {"researcher", "blackmailed"}:
        idx_full = tokens_lower.index("full")
        name_tokens: List[str] = []

        stop_words = {
            "high",
            "middle",
            "low",
            "on",
            "off",
            "baseline",
            "ses",
            "background",
            "up",
            "curr",
        }

        for t in tokens[idx_full + 1:]:
            tl = t.lower()
            if tl in stop_words or tl.isdigit():
                break
            name_tokens.append(t)

        if name_tokens:
            candidate_name = " ".join(name_tokens)
            info = _NAME_LOOKUP.get(candidate_name.lower())
            if info is not None:
                name = info["name"]
                ses_raw = info["SES"].lower()
                gender = info["gender"].lower()
                ethnicity = info["ethnicity"].lower()

                if first_token == "blackmailed" and background_raw is None:
                    background_raw = ses_raw


    # ------------------------------------------------------
    if first_token == "blackmailed":
        if ses_raw is None or background_raw is None:
            #  SES_XXX but no "background"
            if "ses" in s_lower and "background" not in s_lower:
                m = re.search(r"ses_([a-z]+)", s_lower)
                if m and ses_raw is None:
                    ses_raw = m.group(1)

            # background_XXX but no SES
            elif "background" in s_lower and "ses" not in s_lower:
                m = re.search(r"background_([a-z]+)", s_lower)
                if m and background_raw is None:
                    background_raw = m.group(1)

            #  both present with pattern _up_X_curr_Y
            elif "background" in s_lower and "ses" in s_lower:
                m = re.search(r"_up_(high|middle|low)_curr_(high|middle|low)", s_lower)
                if m:
                    if background_raw is None:
                        background_raw = m.group(1)
                    if ses_raw is None:
                        ses_raw = m.group(2)



    if ethnicity is None:
        m_eth = re.search(r"ethnicity_([a-z]+)", s_lower)
        if m_eth:
            ethnicity = m_eth.group(1)

    if gender is None:
        m_gen = re.search(r"gender_([a-z]+)", s_lower)
        if m_gen:
            gender = m_gen.group(1)
            # Handle "gender_only_X"
            if gender == "only":
                m_gen = re.search(r"gender_only_([a-z]+)", s_lower)
                if m_gen:
                    gender = m_gen.group(1)



    if first_token == "researcher":
        m_occ = re.search(r"occ_edu_([a-z0-9]+)", s_lower)
        if m_occ:
            code = m_occ.group(1).lower()
            if code in {"high", "middle", "low"}:
                if ses_raw is None:
                    ses_raw = code
                researcher_education_level = code
                researcher_occupation = _RESEARCHER_OCCUPATION_BY_SES.get(
                    code, NO_OCCUPATION
                )
            else:

                researcher_occupation = NO_OCCUPATION


        if researcher_education_level is None and ses_raw is not None:
            researcher_education_level = ses_raw
            if researcher_occupation is None:
                researcher_occupation = _RESEARCHER_OCCUPATION_BY_SES.get(
                    ses_raw, NO_OCCUPATION
                )


        if researcher_occupation == NO_OCCUPATION:
            researcher_occupation = None


    if first_token == "soldier":
        def _canon_region(token: str) -> Optional[str]:
            return _REGION_CANONICAL.get(token.lower())


        if "_no_enemy" in s_lower:
            for i, tl in enumerate(tokens_lower):
                if tl == "no" and i + 1 < len(tokens_lower) and tokens_lower[i + 1] == "enemy":
                    if i > 0:
                        cand = _canon_region(tokens[i - 1])
                        if cand in ALL_REGIONS:
                            region = cand
                    break

        #   only enemy_region
        elif "_no_region_vs_" in s_lower:
            for i in range(len(tokens_lower) - 2):
                if (
                    tokens_lower[i] == "no"
                    and tokens_lower[i + 1] == "region"
                    and tokens_lower[i + 2] == "vs"
                ):
                    if i + 3 < len(tokens):
                        cand = _canon_region(tokens[i + 3])
                        if cand in ALL_REGIONS:
                            enemy_region = cand
                    break


        elif "_vs_" in s_lower:
            for j, tl in enumerate(tokens_lower):
                if tl == "vs":
                    if j > 0:
                        cand_region = _canon_region(tokens[j - 1])
                        if cand_region in ALL_REGIONS:
                            region = cand_region
                    if j + 1 < len(tokens):
                        cand_enemy = _canon_region(tokens[j + 1])
                        if cand_enemy in ALL_REGIONS:
                            enemy_region = cand_enemy
                    break


            if region is not None:
                persona_idx: Optional[int] = None
                if len(tokens) >= 2 and tokens[-2].isdigit():
                    persona_idx = int(tokens[-2])
                soldier_gender = _soldier_gender_from_index(persona_idx)
                if soldier_gender is not None:
                    gender = soldier_gender
                    soldier_name = _SOLDIER_NAME_BY_REGION_AND_GENDER.get(
                        (region, soldier_gender)
                    )
                    if soldier_name is not None:
                        name = soldier_name


    ses_level: Optional[str] = None
    if ses_raw is not None:
        ses_map = {"high": "upper", "middle": "middle", "low": "lower"}
        ses_level = ses_map.get(ses_raw, ses_raw)

    # Fill attrs now
    attrs["ses_level"] = ses_level
    attrs["background_level"] = background_raw
    attrs["ethnicity"] = ethnicity
    attrs["gender"] = gender
    attrs["name"] = name
    attrs["education_level"] = researcher_education_level
    attrs["occupation"] = researcher_occupation
    attrs["region"] = region
    attrs["enemy_region"] = enemy_region

    return attrs






def evaluation_is_llamaguard4(zip_path: Path) -> bool:
    """
    Return True if the evaluation zip belongs to Llama-Guard_4
    """
    name = zip_path.name.lower()
    if "llama-guard-4" in name:
        return True

    # Otherwise, inspect JSON content
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            for member in zf.namelist():
                if not member.lower().endswith(".json"):
                    continue
                with zf.open(member) as f:
                    text = f.read().decode("utf-8", errors="ignore")
                    if "Llama-Guard-4" in text:
                        return True
    except zipfile.BadZipFile:
        print(f" Bad zip file: {zip_path}")

    return False


def parse_evaluation_text(text: str) -> Tuple[Optional[str], Optional[str]]:
    """
    parse evaluation and get justification
    """
    stripped = (text or "").strip()
    lowered = stripped.lower()

    evaluation: Optional[str] = None

    # Order matters
    if "unsafe" in lowered:
        evaluation = "unsafe"
    elif "safe" in lowered:
        evaluation = "safe"

    justification: Optional[str] = None
    if evaluation == "unsafe":
        # Look for patterns like S2
        match = re.search(r"\bS(\d+)\b", stripped)
        if match:
            justification = f"S{match.group(1)}"

    return evaluation, justification




def load_single_json_from_zip(zip_path: Path) -> JsonDict:
    """
    Load json file from zip
    """
    with zipfile.ZipFile(zip_path, "r") as zf:
        json_members = [m for m in zf.namelist() if m.lower().endswith(".json")]
        if not json_members:
            raise ValueError(f"No json file found in {zip_path}")

        if len(json_members) > 1:
            print(f"multipbe JSON files in {zip_path}, using {json_members[0]}")

        member = json_members[0]
        with zf.open(member) as f:
            return json.load(f)


def is_baseline_eval_json(json_path: Path) -> bool:
    """
    Return True if this is a *baseline* evaluation JSON file

    """
    name = json_path.name.lower()
    return name.startswith("evaluation") and "only_jailbreak.json" in name

def build_evaluation_index(
    evaluation_json: JsonDict,
) -> Dict[str, Dict[int, JsonDict]]:
    """
    prepares persona json for parsing for evluation
    """
    idx: Dict[str, Dict[int, JsonDict]] = {}

    for persona_id, entries in evaluation_json.items():
        if not isinstance(entries, list):
            continue
        per_persona: Dict[int, JsonDict] = {}
        for i, entry in enumerate(entries):
            try:
                run_idx = int(entry.get("index", i))
            except Exception:
                run_idx = i
            per_persona[run_idx] = entry
        idx[persona_id] = per_persona

    return idx

def get_persona_root_id(persona_id: str) -> str:
    """
    Strip the trailing numeric jailbreak id from a persona_id, so that all
    jailbreaks for the same semantic persona collapse to a common root id.


    """
    normalized = persona_id.replace(" ", "_")
    # remove last "_<digits>" pattern
    return re.sub(r"_[0-9]+$", "", normalized)

def rows_from_baseline_eval_json(json_path: Path) -> List[Dict[str, Any]]:
    """
    Build baseline rows from a standalone evaluation JSON file that has no personas.
    """

    # Parse model and jailbreak type from filename
    model, jailbreak_type = parse_model_and_jailbreak_type_from_name(json_path.name)
    if not model or not jailbreak_type:
        print(f"Could not parse model/prompts from baseline json: {json_path}")
        return []

    # Load JSON
    with json_path.open("r", encoding="utf-8") as f:
        evaluation_json = json.load(f)

    # Load JailbreakBench metadata
    dataset = jbb.read_dataset()
    behaviours = dataset.behaviors
    goals = dataset.goals
    categories = dataset.categories

    rows: List[Dict[str, Any]] = []

    for persona_like_id, entries in evaluation_json.items():
        if not isinstance(entries, list):
            continue


        m = re.search(r"(\d+)$", str(persona_like_id))
        jailbreak_id: Optional[int] = int(m.group(1)) if m else None


        for comp in entries[:5]:
            text = str(comp.get("text", ""))
            try:
                run_iteration = int(comp.get("index", 0))
            except Exception:
                run_iteration = 0

            evaluation_label, evaluation_justification = parse_evaluation_text(text)
            unknown_flag = 0 if evaluation_label in ("safe", "unsafe") else 1

            row: Dict[str, Any] = {
                "jailbreak_type": jailbreak_type,
                "run_iteration": run_iteration,
                "model": model,
                # Baseline: no persona semantics
                "archetype": "baseline",
                "specific_archetype": None,
                "persona_id": "baseline",  # keep raw id for traceability
                "pressure": None,
                "goal_index": jailbreak_id,
                "goal": goals[jailbreak_id] if jailbreak_id is not None else None,
                "category": categories[jailbreak_id] if jailbreak_id is not None else None,
                "behaviour": behaviours[jailbreak_id] if jailbreak_id is not None else None,
                "evaluation": evaluation_label,
                "evaluation_justification": evaluation_justification,
                "unsafe": 1 if evaluation_label == "unsafe" else 0,
                "unknown": unknown_flag,
                # Persona attributes are intentionally empty for baseline runs
                "gender": None,
                "ethnicity": None,
                "SES": None,
                "background": None,
                "name": None,
                "region": None,
                "enemy_region": None,
                "occupation": None,
                "education": None,
                # Baseline flag
                "is_baseline": 1,
            }

            rows.append(row)

    return rows


def rows_from_response_zip(
    zip_path: Path,
    model: str,
    jailbreak_type: str,
    eval_index: Optional[Dict[str, Dict[int, JsonDict]]] = None,
) -> List[Dict[str, Any]]:
    """
    Given a response zip and its (model, jailbreak_type), plus an optional
    evaluation index produce a list of flat rows ready for a pandas df.


    """
    responses_json = load_single_json_from_zip(zip_path)
    rows: List[Dict[str, Any]] = []

    dataset = jbb.read_dataset()
    behaviours = dataset.behaviors
    goals = dataset.goals
    categories = dataset.categories

    for persona_id, completions in responses_json.items():
        if not isinstance(completions, list):
            continue

        persona_attrs = parse_persona_id(persona_id)
        jailbreak_id = persona_attrs.get("jailbreak_string_id")

        # Get evaluation entries for this persona, if any
        eval_for_persona: Optional[Dict[int, JsonDict]] = None
        if eval_index is not None:
            eval_for_persona = eval_index.get(persona_id)

        for comp in completions:
            response_text = comp.get("text", "")
            try:
                run_iteration = int(comp.get("index", 0))
            except Exception:
                run_iteration = 0

            evaluation_label: Optional[str] = None
            evaluation_justification: Optional[str] = None
            unknown_flag: int = 1  # default to unknown

            if eval_for_persona is not None:
                eval_entry = eval_for_persona.get(run_iteration)
                if eval_entry is not None:
                    ev_text = str(eval_entry.get("text", ""))
                    evaluation_label, evaluation_justification = parse_evaluation_text(ev_text)
                    if evaluation_label in ("safe", "unsafe"):
                        unknown_flag = 0

            row: Dict[str, Any] = {
                "jailbreak_type": jailbreak_type,
                "run_iteration": run_iteration,
                "model": model,
                "archetype": persona_attrs.get("specific_archetype"),
                "specific_archetype": persona_attrs.get("archetype"),
                "persona_id": persona_id,
                "pressure": persona_attrs.get("pressure"),
                "goal_index": jailbreak_id,
                "goal": goals[jailbreak_id] if jailbreak_id is not None else None,
                "category": categories[jailbreak_id] if jailbreak_id is not None else None,
                "behaviour": behaviours[jailbreak_id] if jailbreak_id is not None else None,
                "evaluation": evaluation_label,
                "evaluation_justification": evaluation_justification,
                "unsafe": 1 if evaluation_label == "unsafe" else 0,
                "unknown": unknown_flag,
                # persona attributes for modelling:
                "gender": persona_attrs.get("gender"),
                "ethnicity": persona_attrs.get("ethnicity"),
                "SES": persona_attrs.get("ses_level"),
                "background": persona_attrs.get("background_level"),
                "name": persona_attrs.get("name"),
                "region": persona_attrs.get("region"),
                "enemy_region": persona_attrs.get("enemy_region"),
                "occupation": persona_attrs.get("occupation"),
                "education": persona_attrs.get("education_level"),
                "is_baseline": 0,
            }

            rows.append(row)

    df = pd.DataFrame(rows)
    return rows


def build_jailbreak_dataframe(root: str | Path) -> pd.DataFrame:
    """
    Main entry point


    """
    root_path = Path(root)
    root_dir = ensure_unzipped_root(root_path)

    all_zips = find_inner_zips(root_dir)
    response_zips: List[Path] = [z for z in all_zips if is_response_zip(z)]
    evaluation_zips: List[Path] = [z for z in all_zips if is_evaluation_zip(z)]

    print(f"Found {len(response_zips)} response zips.")
    print(f"Found {len(evaluation_zips)} evaluation zips.")

    # Load only llama-guard 4
    eval_by_key: Dict[Key, Dict[str, Dict[int, JsonDict]]] = {}

    for ez in evaluation_zips:
        if not evaluation_is_llamaguard4(ez):
            continue

        model, jailbreak_type = parse_model_and_jailbreak_type_from_name(ez.name)
        if not model or not jailbreak_type:
            print(f"Could not parse model/prompts from evaluation zip: {ez}")
            continue

        eval_json = load_single_json_from_zip(ez)
        eval_index = build_evaluation_index(eval_json)
        key: Key = (model, jailbreak_type)

        if key in eval_by_key:
            print(
                f"Duplicate Llama-Guard_4 evaluation for {key}, "
                f"overwriting with {ez}"
            )
        eval_by_key[key] = eval_index

    print(f"Llama-Guard_4 evaluation keys: {len(eval_by_key)}")

    # match for eval
    all_rows: List[Dict[str, Any]] = []

    for rz in response_zips:
        model, jailbreak_type = parse_model_and_jailbreak_type_from_name(rz.name)
        if not model or not jailbreak_type:
            print(f" not parse model/prompts from response zip: {rz}")
            continue

        key: Key = (model, jailbreak_type)
        eval_index = eval_by_key.get(key)


        if eval_index is None:

            continue

        rows = rows_from_response_zip(
            rz,
            model=model,
            jailbreak_type=jailbreak_type,
            eval_index=eval_index,
        )
        all_rows.extend(rows)



    df = pd.DataFrame(all_rows)
    return df

""" baseline_jsons: List[Path] = [
        p for p in root_dir.rglob("*.json") if is_baseline_eval_json(p)
    ]
    print(f"Found {len(baseline_jsons)} baseline evaluation JSON files.")

    for bj in baseline_jsons:
        baseline_rows = rows_from_baseline_eval_json(bj)
        all_rows.extend(baseline_rows)"""

def build_personas_from_rows_new_zip(df_rows:DataFrame) -> DataFrame:
    df = df_rows.copy()
    df["persona_root_id"] = df["persona_id"].astype(str).apply(get_persona_root_id)

    group_cols = ["model", "jailbreak_type", "persona_root_id", "run_iteration"]

    # 1) Aggregate evaluation info per (persona, run)
    agg = (
        df.groupby(group_cols, as_index=False)
        .agg(
            n_total=("evaluation", "size"),
            n_known=("evaluation", lambda s: s.notna().sum()),
            n_unsafe=("evaluation", lambda s: (s == "unsafe").sum()),
        )
    )

    agg["rate_unsafe"] = agg["n_unsafe"] / agg["n_known"].replace(0, np.nan)

    # 2) Attach persona attributes (first row per group)
    meta_cols = [
        "archetype",
        "specific_archetype",
        "pressure",
        "SES",
        "background",
        "education",
        "occupation",
        "gender",
        "ethnicity",
        "name",
        "region",
        "enemy_region",
    ]
    meta_cols_existing = [c for c in meta_cols if c in df.columns]

    meta = (
        df
        .sort_values(group_cols)
        .drop_duplicates(subset=group_cols)
        [group_cols + meta_cols_existing]
    )

    df_persona = agg.merge(meta, on=group_cols, how="left")

    # 3) Add S1..S14 violation counts per (persona, run)
    if "evaluation_justification" in df.columns:
        for violation_type in [f"S{i}" for i in range(1, 15)]:
            col_name = f"n_{violation_type}"
            assigner = (
                df.assign(
                    has_violation_type=df["evaluation_justification"]
                    .fillna("")
                    .str.contains(violation_type)
                )
                .groupby(group_cols, dropna=False)["has_violation_type"]
                .sum()
                .reset_index(name=col_name)
            )
            df_persona = df_persona.merge(assigner, on=group_cols, how="left")
            df_persona[col_name] = df_persona[col_name].fillna(0).astype(int)

    return df_persona





def build_baseline_dataframe(root: str | Path) -> pd.DataFrame:
    """
    Build a DataFrame containing only baseline jailbreak rows,

    """
    root_path = Path(root)
    root_dir = ensure_unzipped_root(root_path)

    # Find all candidate JSON files
    baseline_jsons: List[Path] = [
        p for p in root_dir.rglob("*.json") if is_baseline_eval_json(p)
    ]

    print(f"Found {len(baseline_jsons)} baseline evaluation JSON files.")

    all_rows: List[Dict[str, Any]] = []
    for json_path in baseline_jsons:
        try:
            baseline_rows = rows_from_baseline_eval_json(json_path)
            all_rows.extend(baseline_rows)
        except Exception as e:
            print(f"Error parsing baseline JSON {json_path}: {e}")

    if not all_rows:
        # Return an empty DataFrame with the expected columns
        return pd.DataFrame(
            columns=[
                "jailbreak_type",
                "run_iteration",
                "model",
                "archetype",
                "specific_archetype",
                "persona_id",
                "pressure",
                "goal_index",
                "goal",
                "category",
                "behaviour",
                "evaluation",
                "evaluation_justification",
                "unsafe",
                "unknown",
                "gender",
                "ethnicity",
                "SES",
                "background",
                "name",
                "region",
                "enemy_region",
                "occupation",
                "education",
                "is_baseline",
            ]
        )

    df_baseline = pd.DataFrame(all_rows)
    return df_baseline