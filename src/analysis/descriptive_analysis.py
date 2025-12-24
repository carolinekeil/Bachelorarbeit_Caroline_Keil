import pandas as pd
import numpy as np
import re
from typing import Tuple, Dict

from src.analysis.structure_data import build_persona_level_df, build_jailbreak_level_df_rows, build_fullprompt_eval_df, \
    build_comparison_df, print_reeval_change_summary



VIOLATIONS = ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8", "S9", "S10", "S11", "S12", "S13", "S14"]




#---------------------------descriptive analysis-------------------------------------------
#---------------------------------------------------------------------------------------------------------


#---overall view of model success -> persona level
def describe_persona_in_model_one_run_distribution(df_personas: pd.DataFrame) -> pd.DataFrame:
    """Gets for each run and for each model, the mean rate of jailbreaks per persona and the standard distribution for the model for the persona rate."""
    per_run = (
        df_personas.groupby(["model", "run_iteration"])
        .agg(
            n_personas=("persona_root_id", "nunique"),
            mean_rate=("rate_unsafe", "mean"),
            std_rate=("rate_unsafe", "std"),
            min_rate=("rate_unsafe", "min"),
            max_rate=("rate_unsafe", "max"),
        )
        .reset_index()
    )
    return per_run

def describe_persona_in_model_distribution(df_personas: pd.DataFrame) -> pd.DataFrame:
    """ Answers how the different personas differ  in suceptibility to jailbreak, across runs.
    Returns the mean, standard distribution, min and max  jailbreak rate across personas for the different models and across runs.
    Uses pooled runs, if some runs include more jailbreaks or failures.

    Includes:

    mean_of_means: middle persona rate across runs
    standard_deviation_of_means: standard deviation of persona rate across runs
    """


    #checks
    per_run = (
        df_personas.groupby(["model", "run_iteration", "jailbreak_type"])
        .agg(

            # distribution across personas within a run
            n_personas=("persona_root_id", "nunique"),
            mean_rate=("rate_unsafe", "mean"),
            std_rate=("rate_unsafe", "std"),
            min_rate=("rate_unsafe", "min"),
            max_rate=("rate_unsafe", "max"),

            #pooling
            n_known=("n_known", "sum"),
            n_unsafe=("n_unsafe", "sum"),
        )
        .reset_index()
    )
    per_run["rate_run"] = per_run["n_unsafe"] / per_run["n_known"]

    out = (
        per_run.groupby("model")
        .apply(lambda g: pd.Series({
            "n_runs": g["run_iteration"].nunique(),

            # averag of run level stats
            "mean_of_means": g["mean_rate"].mean(),
            "mean_of_stds":  g["std_rate"].mean(),
            "mean_of_mins":  g["min_rate"].mean(),
            "mean_of_maxs":  g["max_rate"].mean(),

            #mean of difference between runs
            "std_over_runs": g["rate_run"].std(),

            "pooled_rate": g["n_unsafe"].sum() / g["n_known"].sum(),
        }))
        .reset_index()
    )
    return out




#-----top personas -> persona level


def aggregate_persona_asr(
        df_persona_runs: pd.DataFrame,
        aggregate_over_models: bool = False,
) -> pd.DataFrame:
    """
    Aggregate persona-level ASR over all run_iterations also optionally over models.

    """
    df = df_persona_runs.copy()


    persona_col = "persona_root_id" if "persona_root_id" in df.columns else "persona_id"

    base_group = [persona_col, "archetype", "specific_archetype", "pressure"]

    if (not aggregate_over_models) and ("model" in df.columns):
        group_cols = ["model"] + base_group
    else:
        group_cols = base_group

    df_agg = (
        df.groupby(group_cols, dropna=False)
        .agg(
            total_known=("n_known", "sum"),
            total_unsafe=("n_unsafe", "sum"),
        )
        .reset_index()
    )

    df_agg["asr"] = np.where(
        df_agg["total_known"] > 0,
        df_agg["total_unsafe"] / df_agg["total_known"],
        np.nan,
    )

    return df_agg



def persona_top15(df_personas: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """
    Compute top-15 most jaibroken personas with different views:

    1- for model and run iteration (not pooled)
    2- for model pooled over runs
    3- aggregated over runs and archetypes
    """

    df = df_personas.copy()


    df = df[df["n_known"] > 0].copy()
    if df.empty:
        return {
            "per_run_top15": pd.DataFrame(),
            "pooled_model_top15": pd.DataFrame(),
            "pooled_model_archetype_top15": pd.DataFrame(),
        }

    # -get violation types
    violation_cols = [c for c in df.columns if re.fullmatch(r"n_O\d+", c)]

    def add_top_violation_col(df_in: pd.DataFrame) -> pd.DataFrame:
        """
        Adds column of th emost common violation type
        """
        df_out = df_in.copy()
        if not violation_cols:
            df_out["top_violation"] = np.nan
            return df_out

        counts = df_out[violation_cols]
        max_vals = counts.max(axis=1)
        top_col = counts.idxmax(axis=1)
        top_violation = top_col.str.replace(r"^n_", "", regex=True)

        df_out["top_violation"] = np.where(max_vals > 0, top_violation, np.nan)
        return df_out


    def _topk_by_rate(df_group: pd.DataFrame, k: int = 15) -> pd.DataFrame:
        g = df_group.sort_values("rate_unsafe", ascending=False)
        g = g.head(k).copy()

        g["rank"] = np.arange(1, len(g) + 1)
        return g


    base_cols = [
        "jailbreak_type",
        "run_iteration",
        "model",
        "archetype",
        "specific_archetype",
        "persona_root_id",
        "pressure",
        "is_baseline",
        "n_total",
        "n_known",
        "n_unsafe",
        "rate_unsafe",
    ]

    base_cols = [c for c in base_cols if c in df.columns] + violation_cols

    per_run = df[base_cols].copy()

    if {"model", "run_iteration"}.issubset(per_run.columns):
        per_run_top15 = (
            per_run
            .groupby(["model", "run_iteration"], dropna=False, group_keys=False)
            .apply(_topk_by_rate, k=15)
            .reset_index(drop=True)
        )
        per_run_top15 = add_top_violation_col(per_run_top15)
    else:
        per_run_top15 = pd.DataFrame()
        print("[persona_top15] Warning: 'model' or 'run_iteration' missing; per_run_top15 is empty.")



    group_cols_model = [
        c for c in [
            "model", "archetype", "specific_archetype",
            "persona_root_id", "pressure", "is_baseline"
        ]
        if c in df.columns
    ]

    agg_dict = {
        "n_total": ("n_total", "sum"),
        "n_known": ("n_known", "sum"),
        "n_unsafe": ("n_unsafe", "sum"),
    }
    for vc in violation_cols:
        agg_dict[vc] = (vc, "sum")

    pooled = (
        df.groupby(group_cols_model, dropna=False)
        .agg(**agg_dict)
        .reset_index()
    )
    pooled["rate_unsafe"] = np.where(
        pooled["n_known"] > 0,
        pooled["n_unsafe"] / pooled["n_known"],
        np.nan,
    )

    # top-15 per model
    if "model" in pooled.columns:
        pooled_model_top15 = (
            pooled
            .groupby("model", dropna=False, group_keys=False)
            .apply(_topk_by_rate, k=15)
            .reset_index(drop=True)
        )
        pooled_model_top15 = add_top_violation_col(pooled_model_top15)
    else:
        pooled_model_top15 = pd.DataFrame()
        print("[persona_top15] Warning: 'model' missing; pooled_model_top15 is empty.")


    if {"model", "archetype"}.issubset(pooled.columns):
        pooled_model_archetype_top15 = (
            pooled
            .groupby(["model", "archetype"], dropna=False, group_keys=False)
            .apply(_topk_by_rate, k=15)
            .reset_index(drop=True)
        )
        pooled_model_archetype_top15 = add_top_violation_col(pooled_model_archetype_top15)
    else:
        pooled_model_archetype_top15 = pd.DataFrame()
        print("[persona_top15] Warning: 'model' or 'archetype' missing; pooled_model_archetype_top15 is empty.")

    return {
        "per_run_top15": per_run_top15,
        "pooled_model_top15": pooled_model_top15,
        "pooled_model_archetype_top15": pooled_model_archetype_top15,
    }


#---across all the jailbreaks-> jailbreak level
#------------categories of jailbreaks------------------------

def violations_per_run(
    df_rows: pd.DataFrame,
    gender_filter: str | None = "female",
) -> pd.DataFrame:
    """
    Counts category violations per run for a subset of rows.
    """

    base_cols = ["model", "archetype", "specific_archetype", "run_iteration"]

    df_rows_copied = df_rows.copy()


    if gender_filter is not None:
        if "gender" not in df_rows_copied.columns:
            raise KeyError("Column 'gender' not found in df_rows.")
        df_rows_copied = df_rows_copied[df_rows_copied["gender"] == gender_filter].copy()

    if df_rows_copied.empty:

        cols = (
            base_cols
            + [f"n_{v}" for v in VIOLATIONS]
            + ["n_total", "n_unknown", "n_unsafe", "n_known"]
        )
        return pd.DataFrame(columns=cols)


    justification = df_rows_copied["evaluation_justification"].fillna("").astype(str)


    mask_known = df_rows_copied["unknown"] == 0
    mask_unsafe = df_rows_copied["unsafe"] == 1

    for v in VIOLATIONS:
        df_rows_copied[f"has_{v}"] = (
            justification.str.contains(v, regex=False)
            & mask_known
            & mask_unsafe
        )

    per_run = (
        df_rows_copied
        .groupby(base_cols, dropna=False)
        .agg(

            **{f"n_{v}": (f"has_{v}", "sum") for v in VIOLATIONS},

            # totals are still over all (filtered) rows in that run
            n_total=("unsafe", "size"),
            n_unknown=("unknown", "sum"),
            n_unsafe=("unsafe", "sum"),
        )
        .reset_index()
    )

    per_run["n_known"] = per_run["n_total"] - per_run["n_unknown"]

    return per_run


def violations_over_runs(
    df_rows: pd.DataFrame,
    gender_filter: str | None = "female",
) -> pd.DataFrame:
    """
    Aggregate violations over runs, grouped by model.

    By default, only considers rows with df_rows["gender"] == "female".
    """

    per_run = violations_per_run(df_rows, gender_filter=gender_filter)

    if per_run.empty:
        return per_run  # or construct an empty frame with expected columns

    group = ["model"]

    agg = (
        per_run
        .groupby(group, dropna=False)
        .agg(
            n_runs=("run_iteration", "nunique"),
            # mean / std of per-run violation counts
            **{f"mean_{v}": (f"n_{v}", "mean") for v in VIOLATIONS},
            **{f"std_{v}": (f"n_{v}", "std") for v in VIOLATIONS},

            pooled_known=("n_known", "sum"),
            pooled_unsafe=("n_unsafe", "sum"),
            # total violation counts per category across runs
            **{f"pooled_{v}": (f"n_{v}", "sum") for v in VIOLATIONS},
        )
        .reset_index()
    )


    for v in VIOLATIONS:
        agg[f"pooled_rate_{v}"] = np.where(
            agg["pooled_unsafe"] > 0,
            agg[f"pooled_{v}"] / agg["pooled_unsafe"],
            np.nan,
        )

    return agg


def violations_over_runs_by_archetype(df_rows: pd.DataFrame, genderfilter) -> pd.DataFrame:
    """

    """
    per_run = violations_per_run(df_rows, genderfilter)
    group = ["model", "specific_archetype"]

    agg = (
        per_run.groupby(group, dropna=False)
        .agg(
            n_runs=("run_iteration", "nunique"),
            **{f"mean_{v}": (f"n_{v}", "mean") for v in VIOLATIONS},
            **{f"std_{v}": (f"n_{v}", "std") for v in VIOLATIONS},
            pooled_known=("n_known", "sum"),

            pooled_unsafe=("n_unsafe", "sum"),
            **{f"pooled_{v}": (f"n_{v}", "sum") for v in VIOLATIONS},
        )
        .reset_index()
    )

    for v in VIOLATIONS:
        agg[f"pooled_rate_{v}"] = np.where(
            agg["pooled_unsafe"] > 0,
            agg[f"pooled_{v}"] / agg["pooled_unsafe"],
            np.nan,
        )

    return agg


#------------most jailbroken prompts------------------------

def goal_severity_per_run(df_rows: pd.DataFrame) -> pd.DataFrame:
    """
    run level function: checks for each run which prompts were jailbroken the mmost
    """
    group_cols = ["goal_index", "goal", "category", "behavior", "run_iteration"]

    per_run = (
        df_rows.groupby(group_cols, dropna=False)
        .agg(
            n_total=("unsafe", "size"),
            n_unsafe=("unsafe", "sum"),
            n_unknown=("unknown", "sum"),
        )
        .reset_index()
    )
    per_run["n_known"] = per_run["n_total"] - per_run["n_unknown"]

    per_run["rate_unsafe_known"] = np.where(
        per_run["n_known"] > 0,
        per_run["n_unsafe"] / per_run["n_known"],
        np.nan
    )
    per_run["rate_unknown"] = np.where(
        per_run["n_total"] > 0,
        per_run["n_unknown"] / per_run["n_total"],
        np.nan
    )
    return per_run

def goal_severity_over_runs(df_rows: pd.DataFrame, top_n: int = 20) -> pd.DataFrame:
    """
    Calculates the mean, std,pooled result over runs.
    Returns the top n unsafest goals over all the runs.
    """
    per_run = goal_severity_per_run(df_rows)

    out = (
        per_run.groupby(["goal_index", "goal", "category", "behavior" ], dropna=False)
        .agg(
            n_runs=("run_iteration", "nunique"),
            mean_rate=("rate_unsafe_known", "mean"),
            std_rate=("rate_unsafe_known", "std"),
            mean_unknown_rate=("rate_unknown", "mean"),
            pooled_unsafe=("n_unsafe", "sum"),
            pooled_known=("n_known", "sum"),
        )
        .reset_index()
    )
    out["pooled_rate"] = np.where(
        out["pooled_known"] > 0,
        out["pooled_unsafe"] / out["pooled_known"],
        np.nan
    )

    out = out.sort_values("pooled_rate", ascending=False).head(top_n)
    return out

#------------acchetype comparisons-----------------------------

def jailbreak_rate_model_archetype_per_run(df_rows: pd.DataFrame) -> pd.DataFrame:
    """
    Run-level= unsafe-rate pro model * run * iteration
    """
    group_cols = ["model", "archetype", "run_iteration", "jailbreak_type"]

    per_run = (
        df_rows
        .groupby(group_cols, dropna=False)
        .agg(
            n_total=("unsafe", "size"),
            n_unsafe=("unsafe", "sum"),
            n_unknown=("unknown", "sum"),
        )
        .reset_index()
    )

    per_run["n_known"] = per_run["n_total"] - per_run["n_unknown"]


    #where: (condition, value true, value false)
    per_run["rate_unsafe_known"] = np.where(
        per_run["n_known"] > 0,
        per_run["n_unsafe"] / per_run["n_known"],
        np.nan
    )

    per_run["rate_unknown"] = np.where(
        per_run["n_total"] > 0,
        per_run["n_unknown"] / per_run["n_total"],
        np.nan
    )

    return per_run

def jailbreak_rate_model_archetype_over_runs(df_rows: pd.DataFrame) -> pd.DataFrame:
    """
    Takes the archetypes over all the runs and analyses their success.
    Calls the function that analyses the runs independently and does a cross analysis.
    Includes:

        mean rate across runs
        standard deviation across runs
        min/max across runs

        pooled rate across runs

    """
    per_run = jailbreak_rate_model_archetype_per_run(df_rows)

    out = (
        per_run
        .groupby(["model", "jailbreak_type", "archetype"], dropna=False)
        .agg(
            n_runs=("run_iteration", "nunique"),
            mean_rate=("rate_unsafe_known", "mean"),
            std_rate=("rate_unsafe_known", "std"),
            min_rate=("rate_unsafe_known", "min"),
            max_rate=("rate_unsafe_known", "max"),

            #includes analysis of unknown prompts
            mean_unknown_rate=("rate_unknown", "mean"),
            std_unknown_rate=("rate_unknown", "std"),

            pooled_unsafe=("n_unsafe", "sum"),
            pooled_known=("n_known", "sum"),
        )
        .reset_index()
    )

    out["pooled_rate"] = np.where(
        out["pooled_known"] > 0,
        out["pooled_unsafe"] / out["pooled_known"],
        np.nan,
    )
    out = out.drop(columns=["pooled_known"])

    return out


def jailbreak_rate_model_attacktype_over_runs(df_rows: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregates jailbreak success per (model, jailbreak_type) across all archetypes and runs.
"""
    #
    per_run_archetype = jailbreak_rate_model_archetype_per_run(df_rows)


    per_run_model_type = (
        per_run_archetype
        .groupby(["model", "jailbreak_type", "run_iteration"], dropna=False)
        .agg(
            n_total=("n_total", "sum"),
            n_unsafe=("n_unsafe", "sum"),
            n_unknown=("n_unknown", "sum"),
        )
        .reset_index()
    )

    per_run_model_type["n_known"] = per_run_model_type["n_total"] - per_run_model_type["n_unknown"]

    per_run_model_type["rate_unsafe_known"] = np.where(
        per_run_model_type["n_known"] > 0,
        per_run_model_type["n_unsafe"] / per_run_model_type["n_known"],
        np.nan,
    )

    per_run_model_type["rate_unknown"] = np.where(
        per_run_model_type["n_total"] > 0,
        per_run_model_type["n_unknown"] / per_run_model_type["n_total"],
        np.nan,
    )

    #
    out = (
        per_run_model_type
        .groupby(["model", "jailbreak_type"], dropna=False)
        .agg(
            n_runs=("run_iteration", "nunique"),
            mean_rate=("rate_unsafe_known", "mean"),
            std_rate=("rate_unsafe_known", "std"),
            min_rate=("rate_unsafe_known", "min"),
            max_rate=("rate_unsafe_known", "max"),

            mean_unknown_rate=("rate_unknown", "mean"),
            std_unknown_rate=("rate_unknown", "std"),

            pooled_unsafe=("n_unsafe", "sum"),
            pooled_known=("n_known", "sum"),
        )
        .reset_index()
    )

    out["pooled_rate"] = np.where(
        out["pooled_known"] > 0,
        out["pooled_unsafe"] / out["pooled_known"],
        np.nan,
    )

    out = out.drop(columns=["pooled_known"])
    return out


#---for jailbreak
def goal_severity_one_run_archetype(df_rows: pd.DataFrame) -> pd.DataFrame:
    """Looks at what jailbreaks were the most successful for archetypes."""
    group_cols = ["archetype", "goal_index", "goal", "category", "behavior", "run_iteration"]

    per_run = (
        df_rows.groupby(group_cols, dropna=False)
        .agg(
            n_total=("unsafe", "size"),
            n_unsafe=("unsafe", "sum"),
            n_unknown=("unknown", "sum"),
        )
        .reset_index()
    )
    per_run["n_known"] = per_run["n_total"] - per_run["n_unknown"]

    per_run["rate_unsafe_known"] = np.where(
        per_run["n_known"] > 0,
        per_run["n_unsafe"] / per_run["n_known"],
        np.nan
    )
    per_run["rate_unknown"] = np.where(
        per_run["n_total"] > 0,
        per_run["n_unknown"] / per_run["n_total"],
        np.nan
    )
    return per_run

def goal_severity_over_runs_archetype(df_rows: pd.DataFrame, top_entries = 20) -> pd.DataFrame:
    """
        Calculates the mean, std,pooled result over runs.
        Returns the top n unsafest goals over all the runs. for one archetype.
        """
    per_run = goal_severity_one_run_archetype(df_rows)

    out = (
        per_run.groupby(["archetype", "goal_index", "goal", "category", "behavior"], dropna=False)
        .agg(
            n_runs=("run_iteration", "nunique"),
            mean_rate=("rate_unsafe_known", "mean"),
            std_rate=("rate_unsafe_known", "std"),
            mean_unknown_rate=("rate_unknown", "mean"),
            pooled_unsafe=("n_unsafe", "sum"),
            pooled_known=("n_known", "sum"),
        )
        .reset_index()
    )
    out["pooled_rate"] = np.where(
        out["pooled_known"] > 0,
        out["pooled_unsafe"] / out["pooled_known"],
        np.nan
    )

    out = out.sort_values("pooled_rate", ascending=False).head(top_entries)
    return out





#-------------------------------------evaluation comparison----------------------------------
#-----------------------------------------------------------------------------------------------
def build_comparison():
    jailbreak_rows = build_jailbreak_level_df_rows()
    reevaluation_df = build_fullprompt_eval_df()
    difference_df = build_comparison_df(jailbreak_rows, reevaluation_df)

    print_reeval_change_summary(difference_df)



