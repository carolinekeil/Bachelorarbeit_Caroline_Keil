
import pandas as pd
from pathlib import Path

from src.analysis.descriptive_analysis import  describe_persona_in_model_distribution, \
    jailbreak_rate_model_archetype_over_runs, build_comparison, goal_severity_over_runs, \
    goal_severity_over_runs_archetype, persona_top15, violations_over_runs
from src.analysis.extract_from_zip import build_personas_from_rows_new_zip, build_jailbreak_dataframe, \
    build_baseline_dataframe
from src.analysis.logistic_regression_analysis import logistic_attribute_scan, enrich_logit_results

from src.analysis.wilcoxon_analysis import persona_rate_per_run, add_condition_label, wilcoxon_baseline_condition, \
    wilcoxon_pressure_effect, fdr_correction
from src.analysis.shap_analysis import shap_per_archetype, shap_per_model
from src.configurations.paths import OUTPUT_DIR, DF_CACHE_PATH, PERSONAS_CACHE_PATH, BASE_CACHE_PATH


def test_read_in_df_from_zip():
    df_base = build_baseline_dataframe(OUTPUT_DIR)
    #df = build_jailbreak_dataframe(OUTPUT_DIR)
    #personas = build_personas_from_rows_new_zip(df)
    df_base.to_pickle(BASE_CACHE_PATH)
    #personas.to_pickle(PERSONAS_CACHE_PATH)


"""

def test_persona15():
    persona_old = persona_level
    rows_old = jailbreak_rows


    personadic = persona_top15(persona_level)
    return personadic






def test_run_all_wilcoxon_baseline_tests():
    
    Builds df_rates, labels conditions, then runs Wilcoxon baseline-vs-condition
    for each condition and returns ONE combined DataFrame.
    
    all_wilcox = []
    conditions = [
        "gender",
        "ethnicity",
        "SES_only",
        "background",
        "region_only",
        "enemy_only",
        "occ_edu",
    ]

    for cond in conditions:
        wilcox_df = wilcoxon_baseline_condition(df_condition, cond)
        if wilcox_df is not None and len(wilcox_df) > 0:
            wilcox_df["tested_condition"] = cond
            all_wilcox.append(wilcox_df)
    if len(all_wilcox) == 0:
        return pd.DataFrame()

    finished = pd.concat(all_wilcox, ignore_index=True)

    return finished

def test_willcox_pressure():
    pressure = wilcoxon_pressure_effect(df_condition.assign(condition="all"), "all")
    pressure["p_value_str"] = pressure["p_value"].apply(lambda x: f"{x:.3e}")
    fdr_finished = fdr_correction(pressure)
    return fdr_finished

def test_shap_():
    shapp = shap_persona_level_per_archetype(persona_level)
    shap = shap_per_archetype(jailbreak_rows)
    return shap, shapp







def test_results_descriptive():
    desc = describe_persona_in_model_distribution(persona_level)
    print (desc)


def test_results_comparison():
    build_comparison()


def test_jailbreak_archeype():
    archetypes = jailbreak_rate_model_archetype_over_runs(jailbreak_rows)

def test_goal_severity():
    goal_severity = goal_severity_over_runs_archetype(jailbreak_rows)
    return goal_severity

def test_logistic_regression():
    logit_results_dummy_runs = logistic_attribute_scan(jailbreak_rows, include_run_dummy=True)
    logit_results = logistic_attribute_scan(jailbreak_rows)
    enriched = enrich_logit_results(logit_results)
    return logit_results, logit_results_dummy_runs



def test_violations():
    violations = violations_over_runs(jailbreak_rows)
    return violations
"""