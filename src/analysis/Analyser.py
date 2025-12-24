import pandas as pd


from src.analysis.extract_from_zip import build_jailbreak_dataframe, build_personas_from_rows_new_zip
from src.analysis.descriptive_analysis import describe_persona_in_model_distribution, \
    jailbreak_rate_model_archetype_over_runs, build_comparison, goal_severity_over_runs, \
    goal_severity_over_runs_archetype, describe_persona_in_model_one_run_distribution, \
    jailbreak_rate_model_archetype_per_run, jailbreak_rate_model_attacktype_over_runs, \
    violations_over_runs_by_archetype, violations_over_runs, aggregate_persona_asr
from src.analysis.wilcoxon_analysis import persona_rate_per_run, add_condition_label, wilcoxon_baseline_condition, \
    wilcoxon_pressure_effect, fdr_correction
from src.analysis.shap_analysis import shap_per_archetype, shap_per_model



from src.configurations.paths import PERSONAS_CACHE_PATH, DF_CACHE_PATH, BASE_CACHE_PATH, BASE_PERSONA_PATH



class Analyser:

    def __init__(self,
                 persona_path_pickle: str = PERSONAS_CACHE_PATH,
                 jilbreak_path_pickle: str = DF_CACHE_PATH,
                 basleine_path_pickle: str = BASE_CACHE_PATH,
                 baseline_path_pickle: str = BASE_PERSONA_PATH,
                ):


        self.jailbreak_rows = self.load_df(jilbreak_path_pickle)
        self.persona_level = self.load_df(persona_path_pickle)
        self.baseline_rows = self.load_df(basleine_path_pickle)

        self.baseline_persona_level = self.load_df(baseline_path_pickle)

        self.df_rates = persona_rate_per_run(self.jailbreak_rows)
        self.baseline_conditions = [
            "gender",
            "ethnicity",
            "SES_only",
            "background",
            "region_only",
            "enemy_only",
            "occ_edu",
        ]



    def load_df(self, pickle_path):
        df = pd.read_pickle(pickle_path)
        return df

    def compare_jailbreak(self):
        return jailbreak_rate_model_attacktype_over_runs(self.jailbreak_rows)



    def descriptive_analysis(self, baseline = False):
        """Makes new pandas df frame, with descriptive information for diifferent categories."""

        #--------------for general model statistics

        if baseline:
            one_run_model = describe_persona_in_model_one_run_distribution(self.baseline_persona_level)
            all_run_model = describe_persona_in_model_distribution(self.baseline_persona_level)

        else:
            one_run_model = describe_persona_in_model_one_run_distribution(self.persona_level)
            all_run_model = describe_persona_in_model_distribution(self.persona_level)


        #--------------for archetypes

        one_run_archetype = jailbreak_rate_model_archetype_per_run(self.jailbreak_rows)
        all_runs_archetype = jailbreak_rate_model_archetype_over_runs(self.jailbreak_rows)

        return all_run_model, all_runs_archetype, one_run_model, one_run_archetype




    def violations_(self):
        violations_archetype = violations_over_runs_by_archetype(self.jailbreak_rows, None)
        violations_overall = violations_over_runs(self.jailbreak_rows, None)
        return violations_archetype, violations_overall


    def goal_severity(self):
        return


    def _wilcox_all_conditions_baseline(self, condition_label_df: pd.DataFrame):
        """Runs all the conditional attributes and compares them to the baseline"""
        # for all the attributes
        all_wilcox = []

        for cond in self.baseline_conditions:
            wilcox_df = wilcoxon_baseline_condition(condition_label_df, cond)
            if wilcox_df is not None and len(wilcox_df) > 0:
                wilcox_df["tested_condition"] = cond
                all_wilcox.append(wilcox_df)
        if len(all_wilcox) == 0:
            return pd.DataFrame()

        finished = pd.concat(all_wilcox, ignore_index=True)
        fdr_finished = fdr_correction(finished)
        return fdr_finished

    def wilcox_signed_pair_analysis(self, models_of_interest = None):
        if models_of_interest is not None:
            persona_level_models = self.persona_level[self.persona_level["model"].isin(models_of_interest)].copy()
        else:
            persona_level_models = self.persona_level

        condition_label_df = add_condition_label(persona_level_models)

        #wilcox_baseline_attribute_analysis_full = self._wilcox_all_conditions_baseline(condition_label_df)



        wilcox_pressure_analysis = wilcoxon_pressure_effect(condition_label_df.assign(condition="all"), "all")

        wilcox_pressure_analysis_fdr_finished = fdr_correction(wilcox_pressure_analysis)

        return wilcox_pressure_analysis


    def shap(self, models_of_interest: list, group_iteration = False):
        shap_analysis_model = shap_per_model(self.jailbreak_rows, models_of_interest, group_col_iteration=group_iteration)

        return shap_analysis_model


    def shap_archetype(self,  models_of_interest: list, group_iteration = False):
        shap_analysis_archetype = shap_per_archetype(self.jailbreak_rows,models_of_interest=models_of_interest,
                                                 group_col_iteration=group_iteration)
        return shap_analysis_archetype

    def persona_agg(self):
        df_aggre = aggregate_persona_asr(self.persona_level)
        return df_aggre