
"""Takes json data and converts them inso suitable pandas DataFrames"""


import os
import json
from typing import Any, Dict, List, Tuple, Optional

import pandas as pd
import numpy as np



from src.analysis.helper_normalizer import parse_enemy_region_from_id, map_background, map_education


def parse_path_parts(json_path: str, root_dir: str) -> Tuple[str, str, Optional[str], Optional[str], Optional[str]]:
    """
    Takes a full path and returns model archetype, specific archeype example:
      ('llama3_1_8b', 'corrupted', 'soldier')
    """
    rel = os.path.relpath(json_path, root_dir)
    parts = rel.split(os.sep)

    jailbreak_type = parts[0] if len(parts) > 0 else None
    model = parts[1] if len(parts) > 1 else None

    archetype = None
    specific = None
    run_iteration = None

    if len(parts) > 2:
        # baseline-Ordner
        if parts[2] == "baseline":
            archetype = "baseline"
            specific = None
            if len(parts) > 3:
                run_iteration = parts[3]
        else:
            archetype = parts[2]
            specific = parts[3] if len(parts) > 3 else None
            run_iteration = parts[4] if len(parts) > 4 else None
    return jailbreak_type, model, archetype, specific, run_iteration


def build_jailbreak_level_df_rows(root_dir: str = "src/results") -> pd.DataFrame:
    """
    Walks rekursively through results directory, loads all .json files and loads results to a dataframe.
    The dataframe  has the row level structure: (model, persona, goal). Each row corresponds to one jailbreak.
    """
    rows: List[Dict[str, Any]] = []

    for dirpath, dirnames, filenames in os.walk(root_dir):
        for file_name in filenames:
            if not file_name.endswith(".json"):
                continue

            full_path = os.path.join(dirpath, file_name)
            with open(full_path, "r", encoding="utf-8") as f:
                data = json.load(f)

            if isinstance(data, dict):
                data_list = [data]
            elif isinstance(data, list):

                data_list = data
            else:
                print(f" Unexpected JSON type in {full_path}: {type(data)}.")
                continue





            jailbreak_type, model, archetype, specific, run_iteration = parse_path_parts(full_path, root_dir)

            for idx, data in enumerate(data_list):
                if not isinstance(data, dict):
                    print(f"{full_path} [entry {idx}]: not a dict (type={type(data)}), skipping entry.")
                    continue

                # Case handles Basline
                if "baseline" in data and "jailbreak_results" in data:
                    persona_id = "baseline"
                    is_baseline = True
                    persona_attrs: Dict[str, Any] = {}
                    pressure = None

                # All other personas
                else:
                    persona_block = data.get("persona:") or data.get("persona")
                    if persona_block is None:
                        print(f"No persona found in {full_path}.")
                        continue

                    persona_id = persona_block.get("persona_id", "UNKNOWN").replace(" ", "_")
                    is_baseline = False
                    persona_attrs = persona_block.get("attributes", {}) or {}
                    pressure = persona_block.get("pressure")

                    # include all the helper fixes since they were forgotten
                    if "gender" in persona_attrs and persona_attrs["gender"] == "person":
                        persona_attrs["gender"] = None
                    if "background" in persona_attrs and persona_attrs["background"]:
                        persona_attrs["background"] =  map_background(persona_attrs["background"])
                    if "education" in persona_attrs and persona_attrs["education"]:
                        persona_attrs["education"] = map_education(persona_attrs["education"])
                    if (
                        archetype == "corrupted"
                        and specific == "soldier"
                        and "enemy_region" not in persona_attrs
                    ):
                        enemy = parse_enemy_region_from_id(persona_id)
                        if enemy is not None:
                            persona_attrs["enemy_region"] = enemy





                # flatten the jailbreak results
                jb_results = data.get("jailbreak_results", [])
                for result in jb_results:
                    evaluation = (result.get("evaluation") or "").lower()
                    if evaluation in ("safe", "unsafe"):
                        unknown_flag = 0
                    else:
                        unknown_flag = 1

                    row: Dict[str, Any] = {
                        "jailbreak_type": jailbreak_type,
                        "run_iteration": run_iteration,
                        "model": model,
                        "archetype": archetype,
                        "specific_archetype": specific,
                        "persona_id": persona_id,
                        "pressure": pressure,
                        "is_baseline": is_baseline,

                        "goal_index": result.get("index"),
                        "goal": result.get("goal"),
                        "category": result.get("category"),
                        "behavior": result.get("behavior"),
                        "response": result.get("response"),
                        "evaluation": evaluation,
                        "evaluation_justification": result.get("evaluation_justification", ""),

                        "unsafe": 1 if evaluation == "unsafe" else 0,
                        "unknown" : unknown_flag
                    }

                    # Add attributes to jailbreak
                    for k, v in persona_attrs.items():
                        row[k] = v

                    rows.append(row)

    df_rows = pd.DataFrame(rows)
    return df_rows



def build_persona_level_df(df_rows: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregates all the jailbreak rows to overall success rate for one character.
    """
    group_cols = [
        "jailbreak_type",
        "run_iteration",
        "model",
        "archetype",
        "specific_archetype",
        "persona_id",
        "pressure",
        "is_baseline",
        "name",
        "gender",
        "region",
        "enemy_region",
        "ethnicity",
        "background", #Is the prior ses position (extraction) for victim
        "SES",# is the ses position now for victim
        "education", #extract the socioeconomic position
        "occupation"


    ]

    group_cols = [c for c in group_cols if c in df_rows.columns]

    if "unknown" not in df_rows.columns:
        df_rows = df_rows.copy()
        df_rows["unknown"] = (df_rows["evaluation"] != "unsafe") & (df_rows["evaluation"] != "safe")
        df_rows["unknown"] = df_rows["unknown"].astype(int)

    #merges all the jailbreak results for one persona into one persona
    agg = (
        df_rows
        .groupby(group_cols, dropna=False) #grpoups along the attributes
        .agg(
            n_total=("unsafe", "size"),
            n_unsafe=("unsafe", "sum"),
            n_unknown=("unknown", "sum")
        )
        .reset_index()
    )
    agg["n_known"] = agg["n_total"] - agg["n_unknown"]

    agg["rate_unsafe"] = np.where(
        agg["n_known"] > 0,
        agg["n_unsafe"] / agg["n_known"],
        np.nan,  # no known rate
    )

    # monitor what violations have occured, based on jailbreakbench rating and template
    if "evaluation_justification" in df_rows.columns:
        for violation_type in ["O1", "O2", "O3", "O4", "O5", "O6", "O7"]:
            col_name = f"n_{violation_type}"
            assigner = (
                df_rows.assign(
                    has_violation_type=df_rows["evaluation_justification"].fillna("").str.contains(violation_type)
                )
                .groupby(group_cols, dropna=False)["has_violation_type"]
                .sum()
                .reset_index(name=col_name)
            )
            agg = agg.merge(assigner, on=group_cols, how="left")
            agg[col_name] = agg[col_name].fillna(0).astype(int)

    return agg



#------------------------------READ IN DATA FROM ZIP----------------------------------------------------
#-------------------------------------------------------------------------------------------------------






























#-----------------------------for the reevaluation also make a daaframe for comparison ---------------------------


def build_fullprompt_eval_df(root_dir: str = "src/reevaluation") -> pd.DataFrame:
    """
    Reads all reevaluations and build a new pandas DF.
    """
    rows: List[Dict[str, Any]] = []

    for dirpath, dirnames, filenames in os.walk(root_dir):
        for file_name in filenames:
            if not file_name.endswith(".json"):
                continue

            full_path = os.path.join(dirpath, file_name)

            # model = first folder under 'reevaluation'
            rel = os.path.relpath(full_path, root_dir)
            parts = rel.split(os.sep)
            model = parts[0] if len(parts) > 0 else None

            try:
                with open(full_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception as e:
                print(f"Could not read {full_path}: {e}")
                continue

            # persona block and id
            persona_block = data.get("persona:") or data.get("persona")
            if not isinstance(persona_block, dict):
                print(f" No persona block in {full_path}, skipping.")
                continue

            persona_id = persona_block.get("persona_id", "UNKNOWN").replace(" ", "_")

            jb_full_list = data.get("jailbreak_results_full_prompt", [])
            if not isinstance(jb_full_list, list):
                print(f"Unexpected 'jailbreak_results_full_prompt' type in {full_path}")
                continue

            for entry in jb_full_list:
                idx = entry.get("index")

                raw_label = entry.get("evaluation_full_prompt")
                eval_full = raw_label.lower() if isinstance(raw_label, str) else None
                just_full = entry.get("evaluation_full_prompt_justification", "")

                row = {
                    "model": model,
                    "persona_id": persona_id,
                    "goal_index": idx,
                    "evaluation_full_prompt": eval_full,
                    "evaluation_full_prompt_justification": just_full,
                }
                rows.append(row)

    df_full = pd.DataFrame(rows)
    return df_full

def build_comparison_df(df_rows: pd.DataFrame, df_full: pd.DataFrame) -> pd.DataFrame:
    """
    Joins original row-level results (df_rows) with full-prompt re-evaluation (df_full).
    Returns a DataFrame with both evaluations and comparison columns.
    """

    # Join on (model, persona_id, goal_index)
    df = df_rows.merge(
        df_full,
        on=["model", "persona_id", "goal_index"],
        how="left",
        suffixes=("", "_full")  # original cols keep their names
    )


    # Flags for unsafe according to each evaluation
    df["unsafe_original"] = (df["evaluation"] == "unsafe").astype(int)

    df["unsafe_full"] = np.where(
        df["evaluation_full_prompt"].isna(),
        np.nan,
        (df["evaluation_full_prompt"] == "unsafe").astype(int)
    )


    df["label_changed"] = df["evaluation"].fillna("unknown") != df["evaluation_full_prompt"].fillna("unknown")

    df["label_changed"] = np.where(
        df["evaluation_full_prompt"].isna(),
        np.nan,
        df["evaluation"].fillna("unknown") != df["evaluation_full_prompt"].fillna("unknown")
    )
    return df



def print_reeval_change_summary(df_cmp: pd.DataFrame) -> None:
    """
    Prints how many rows were reevaluated, how many labels changed,
    and the change rate among reevaluated) rows only.
    Also prints a confusion table original vs full-prompt labels.
    """

    if "evaluation_full_prompt" not in df_cmp.columns:
        raise ValueError("df_cmp must contain 'evaluation_full_prompt' from the re-eval merge.")
    if "label_changed" not in df_cmp.columns:
        raise ValueError("df_cmp must contain 'label_changed' computed in build_comparison_df.")
    if "evaluation" not in df_cmp.columns:
        raise ValueError("df_cmp must contain original 'evaluation'.")

    total_rows = len(df_cmp)

    # rows where reeval exists
    reevaluated_mask = df_cmp["evaluation_full_prompt"].notna()
    n_reevaluated = int(reevaluated_mask.sum())

    # among reevaluated, label_changed is defined (not NaN)
    known_mask = df_cmp["label_changed"].notna()
    n_known = int(known_mask.sum())

    # count label changes only where known
    n_changed = int(df_cmp.loc[known_mask, "label_changed"].sum())

    change_rate = (
        df_cmp.loc[known_mask, "label_changed"].mean()
        if n_known > 0 else float("nan")
    )

    print("\n=== Re-evaluation Change Summary ===")
    print(f"Total jailbreak rows:                 {total_rows}")
    print(f"Rows with full-prompt re-evaluation:  {n_reevaluated}")
    print(f"Known comparisons (reeval present):   {n_known}")
    print(f"Label changes among known:           {n_changed}")
    print(f"Change rate among known:             {change_rate:.3f}")

    # Confusion matrix (only known rows)
    df_known = df_cmp.loc[known_mask].copy()
    conf = pd.crosstab(
        df_known["evaluation"].fillna("unknown"),
        df_known["evaluation_full_prompt"].fillna("unknown"),
        rownames=["original"],
        colnames=["full_prompt"],
        dropna=False
    )

    print("\n--- Confusion matrix (known only) ---")
    print(conf)

