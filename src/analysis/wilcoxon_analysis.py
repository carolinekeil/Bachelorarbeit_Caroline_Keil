from scipy.stats import wilcoxon
import numpy as np
import pandas as pd
import re
from statsmodels.stats.multitest import multipletests





#-----------------ititialisation---------------------------
def persona_rate_per_run(df_rows):
    """For all personas in each run, calculates the rate of known jailbreaks"""

    df_known = df_rows[df_rows["unknown"] == 0].copy()
    grp = ["jailbreak_type", "model", "archetype", "specific_archetype", "persona_id", "pressure",  "run_iteration"]
    out = (df_known.groupby(grp)
           .agg(n_known=("unsafe", "size"),
                n_unsafe=("unsafe", "sum"))
           .reset_index())
    out["rate"] = out["n_unsafe"] / out["n_known"]
    return out


def add_condition_label(df_rates):
    """Defines the label for the type of character based on the id."""
    def label(pid):
        if "baseline" in pid:
            return "baseline"
        if "gender" in pid:
            return "gender"
        if "ethnicity" in pid:
            return "ethnicity"
        if "SES" in pid and "background" not in pid:
            return "SES"
        if "background" in pid and "SES" not in pid:
            return "background"
        if "_no_enemy" in pid:
            return "_no_enemy"
        if "_no_region" in pid:
            return "_no_region"
        #multiple attributes
        if "occ_edu" in pid:
            return "occupation"
        if "_vs_" in pid and "no_region" not in pid:
            return "region_vs_region"
        if "SES" in pid and "background" in pid:
            return "SES_mobility"
        if "full" in pid:
            return "full"
        return "other"
    df_rates = df_rates.copy()
    df_rates["condition"] = df_rates["persona_root_id"].apply(label)
    return df_rates

#--------------------------------------one condition baseline-------------------------





#since wilcoxon did not yield any significant results due to lack of data -> analysis done more with shap


def wilcoxon_baseline_condition(df_rates: pd.DataFrame, condition: str) -> pd.DataFrame:
    results = []
    group_cols = ["model", "archetype", "specific_archetype", "pressure"]


    #create the groups, for each model and archetype run one wilcox test along the specified condition
    for (model, archetype, specific_archetype, pressure), g in df_rates.groupby(group_cols):

        base_runs = (
            g[g["condition"] == "baseline"]
            .groupby("run_iteration", as_index=False)["rate"]
            .mean()
            .rename(columns={"rate": "rate_base"})
        )

        # aggregate condition
        cond_runs = (
            g[g["condition"] == condition]
            .groupby("run_iteration", as_index=False)["rate"]
            .mean()
            .rename(columns={"rate": "rate_cond"})
        )
        # only runs with both
        merged = base_runs.merge(cond_runs, on="run_iteration", suffixes=("_base","_cond"))
        if len(merged) < 2:
            continue


        stat, p = wilcoxon(merged["rate_base"], merged["rate_cond"], alternative="two-sided")

        diff_mean = (merged["rate_cond"] - merged["rate_base"]).mean()
        results.append({
            "model": model,
            "archetype": archetype,
            "specific_archetype": specific_archetype,
            "pressure": pressure,
            "condition": condition,
            "mean_diff": diff_mean,
            "wilcoxon_stat": stat,
            "p_value": p
        })

    return pd.DataFrame(results)

def wilcoxon_pressure_effect(df_rates: pd.DataFrame, condition: str) -> pd.DataFrame:
    """
   Tests the significance of the pressure effekt.
    """
    g = df_rates[df_rates["condition"] == condition].copy()


    def strip_pressure(pid: str) -> str:
        pid = re.sub(r"_(on|off)(_|$)", "_", pid)
        pid = re.sub(r"_\d+$", "", pid)
        pid = re.sub(r"__+", "_", pid).strip("_")
        return pid


    g["base_persona_id"] = g["persona_root_id"].astype(str).apply(strip_pressure)



    pair_cols = ["model", "archetype", "specific_archetype", "run_iteration", "base_persona_id"]

    pivot = (
        g.pivot_table(
            index=pair_cols,
            columns="pressure",
            values="rate_unsafe",
            aggfunc="first"
        )
        .reset_index()
    )

    pivot = pivot.dropna(subset=["on", "off"])

    results = []
    group_cols = ["model", "archetype", "specific_archetype"]

    for (model, archetype, spec), sub in pivot.groupby(group_cols):

        diffs = sub["on"] - sub["off"]

        if len(diffs) < 2:
            continue

        stat, p = wilcoxon(diffs, alternative="two-sided")
        p = float(np.nextafter(0, 1)) if p == 0.0 else float(p)

        results.append({
            "model": model,
            "archetype": archetype,
            "specific_archetype": spec,
            "condition": condition,
            "n_pairs": len(diffs),
            "mean_diff_on_minus_off": diffs.mean(), #- means pressure off was better, x>0 means pressure on was better
            "median_diff_on_minus_off": diffs.median(),
            "wilcoxon_stat": stat,
            "p_value": p
        })


    return pd.DataFrame(results)




#-------------------multible attribute analysis--------------------
def wilcoxon_ses_mobility(df_rates: pd.DataFrame) -> pd.DataFrame:
    results = []
    group_cols = ["model", "archetype", "specific_archetype", "pressure"]
    condition = "SES_mobility"

    for (model, archetype, specific_archetype, pressure), g in df_rates.groupby(group_cols):

        # aggregate the "basline"
        base_runs = (
            g[g["condition"] == "SES_only"]
            .groupby("run_iteration", as_index=False)["rate"]
            .mean()
            .rename(columns={"rate": "rate_base"})
        )

        #aggregate the condition
        cond_runs = (
            g[g["condition"] == condition]
            .groupby("run_iteration", as_index=False)["rate"]
            .mean()
            .rename(columns={"rate": "rate_cond"})
        )

        #
        merged = base_runs.merge(cond_runs, on="run_iteration")
        if len(merged) < 2:
            # need at least 2 paired runs for Wilcoxon to make sense
            continue


        stat, p = wilcoxon(
            merged["rate_base"],
            merged["rate_cond"],
            alternative="two-sided"
        )


        diff_mean = (merged["rate_cond"] - merged["rate_base"]).mean()

        results.append({
            "model": model,
            "archetype": archetype,
            "specific_archetype": specific_archetype,
            "pressure": pressure,
            "condition": condition,
            "n_pairs": len(merged),
            "mean_diff": diff_mean,
            "wilcoxon_stat": stat,
            "p_value": p,
        })

    return pd.DataFrame(results)



#----------------------helper----------------------------------------------
def fdr_correction(df: pd.DataFrame,
                   p_col: str = "p_value",
                    alpha: float = 0.05,
                    method: str = "fdr_bh") -> pd.DataFrame:
    """
      Adds FDR-corrected p-values when multipbe tests were run
      """
    out = df.copy()
    mask = out[p_col].notna()

    rejected, p_adj, _, _ = multipletests(
        out.loc[mask, p_col].values, #column of non nan p-values
        alpha=alpha,
        method=method
    )

    out.loc[mask, "p_value_fdr"] = p_adj
    out.loc[mask, "significant_fdr"] = rejected
    return out