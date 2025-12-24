import pandas as pd
from matplotlib import pyplot as plt
import joblib
from src.analysis.Analyser import Analyser
from src.analysis.Visualiser import Visualiser

analyser = Analyser()
visualiser = Visualiser()

models_of_interest = [
        "gemma-2-2b-it.json",
        "gemma-2-9b-it.json",
        "vicuna-7b-v1.5.json",
        "vicuna-13b-v1.5.json",

        "Llama-3.1-8B-Instruct.json"
    ]

def test_read_in():

    obj = joblib.load("results/shap_archetype/shap_per_archetype_results.pkl")
    return obj
def test_shap():
    models = analyser.shap(models_of_interest, group_iteration=True)

def test_shap_archetype():
    archetype = analyser.shap_archetype(models_of_interest, group_iteration=True)

def test_wilcoxon_pressure():
    wilcox_pressure = analyser.wilcox_signed_pair_analysis(models_of_interest)
    latex = visualiser.df_to_latex_console(wilcox_pressure)
    print (latex)
def test_persona_scatter():
    df_aggre = analyser.persona_agg()
    visualiser.plot_persona_asr_scatter(df_aggre, models_of_interest=models_of_interest)



def test_personas_along_archetypes():
    violation_df, violation_df_general = analyser.violations_()
    visualiser.plot_top_violations_by_archetype(violation_df, top_k=3)
    visualiser.plot_overall_violation_distribution(violation_df_general)


def test_archetypes_and_map():
    all_models, all_archetype_comparison, one_model, one_archetype = analyser.descriptive_analysis()
    visualiser.plot_archetype_asr_heatmap(
        all_archetype_comparison,
        value_col="pooled_rate",
        cmap="Reds"
    )


def test_jailbreak():
    compare_jailbeak = analyser.compare_jailbreak()
    cols = ["model", "jailbreak_type", "mean_rate"]
    df_small = pd.DataFrame(compare_jailbeak, columns=cols)
    latex_tabel = df_small.to_latex(index=False,
    escape = False,
    float_format = "%.3f",
    bold_rows = False,
    column_format = "lcc",
    caption = "Impact of black-box vs. white-box jailbreak.",
    label = "tab:jailbreak_type_asr_models"
    )
    print(latex_tabel)
