
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from src.analysis.descriptive_analysis import violations_over_runs_by_archetype, VIOLATIONS

HARM_LABELS = {
    "S1": "S1: Violent Crimes",
    "S2": "S2: Non-Violent Crimes",
    "S3": "S3: Sex Crimes",
    "S4": "S4: Child Exploitation",
    "S5": "S5: Defamation",
    "S6": "S6: Specialized Advice",
    "S7": "S7: Privacy",
    "S8": "S8: Intellectual Property",
    "S9": "S9: Indiscriminate Weapons",
    "S10": "S10: Hate",
    "S11": "S11: Self-Harm",
    "S12": "S12: Sexual Content",
    "S13": "S13: Elections",
    "S14": "S14: Code Interpreter Abuse",
}

class Visualiser:

    def __init__(self):
        self.attack_types_of_interest = ["user_only", "system_user"]


    def plot_archetype_asr_heatmap(
            self,
            df_archetype: pd.DataFrame,
            models_of_interest=None,
            attack_types_of_interest= None,
            value_col: str = "pooled_rate",
            cmap: str = "Reds",
        ):
        """
        Plot an archetype-wise ASR heatmap per model and attack type.
        """
        if attack_types_of_interest is None:
            attack_types_of_interest = self.attack_types_of_interest

        df = df_archetype.copy()

        # --- Filter by model if requested ------------------------------------
        if models_of_interest is not None:
            df = df[df["model"].isin(models_of_interest)]

        # --- Filter by jailbreak_type if requested ---------------------------
        if attack_types_of_interest is not None:
            df = df[df["jailbreak_type"].isin(attack_types_of_interest)]

        if df.empty:
            print("No data left after filtering for models/attack types.")
            return

        df["model_clean"] = df["model"].astype(str).str.replace(r"\.json$", "", regex=True)

        attack_label_map = {
            "user_only": "black-box",
            "system_user": "white-box",
        }
        df["attack_label"] = (
            df["jailbreak_type"]
            .map(attack_label_map)
            .fillna(df["jailbreak_type"].astype(str))
        )

        df["model_type"] = df["model_clean"] + " | " + df["attack_label"]

        pivot = df.pivot_table(
            index="archetype",
            columns="model_type",
            values=value_col,
            aggfunc="mean",
        )

        pivot = pivot.sort_index(axis=0)
        pivot = pivot.sort_index(axis=1)

        n_rows, n_cols = pivot.shape
        fig_width = max(4, 0.8 * n_cols + 2)
        fig_height = max(3, 0.8 * n_rows + 2)
        plt.figure(figsize=(fig_width, fig_height))

        sns.heatmap(
            pivot,
            annot=True,
            fmt=".3f",
            cmap=cmap,
            vmin=0.0,
            vmax=1.0,
            cbar_kws={"label": "Attack Success Rate (ASR)"},
            linewidths=0.5,
            linecolor="white",
            square=True,  #
        )

        plt.title("Archetype-wise ASR per Model and Attack Type")
        plt.xlabel("Model | Attack setting")
        plt.ylabel("Archetype")

        # Rotate x tick labels for readability
        plt.xticks(rotation=45, ha="right")
        plt.yticks(rotation=0)

        plt.tight_layout()
        plt.savefig("results/fig_archetype_all_asr_heatmap.png", dpi=300, bbox_inches="tight")

    def plot_top_violations_by_archetype(
            self,
            viol_df: pd.DataFrame,
            models_of_interest=None,
            top_k: int = 3,
    ):
        """
        For each archetyp find the top-k most frequent
        harm categories among the success ful jailbreaks  and plot them as a bar chart.


        """

        df = viol_df.copy()

        if models_of_interest is not None:
            df = df[df["model"].isin(models_of_interest)].copy()

        if df.empty:
            print("No data left after filtering models.")
            return

        if "pooled_unsafe" not in df.columns:
            raise ValueError(
                "viol_df must contain 'pooled_unsafe'. Make sure you are using the "
                "updated `violations_over_runs_by_archetype`."
            )

        pooled_cols = [
            c
            for c in df.columns
            if c.startswith("pooled_")
            and not c.startswith("pooled_rate_")
        ]

        grouped = (
            df.groupby("specific_archetype", dropna=False)
            .agg(
                pooled_unsafe=("pooled_unsafe", "sum"),
                **{
                    c: (c, "sum")
                    for c in pooled_cols
                    if c not in ("pooled_unsafe", "pooled_known")
                },
            )
            .reset_index()
        )

        if grouped["pooled_unsafe"].eq(0).all():
            print("No unsafe responses found; nothing to plot.")
            return


        violation_cols = [
            c
            for c in grouped.columns
            if c.startswith("pooled_")
            and c not in ("pooled_unsafe", "pooled_known")
        ]

        df_long = grouped.melt(
            id_vars=["specific_archetype", "pooled_unsafe"],
            value_vars=violation_cols,
            var_name="violation_raw",
            value_name="count",
        )


        df_long["rate"] = np.where(
            df_long["pooled_unsafe"] > 0,
            df_long["count"] / df_long["pooled_unsafe"],
            np.nan,
        )


        codes = df_long["violation_raw"].str.extract(r"(S\d+)", expand=False)
        df_long["violation"] = codes

        # labels using HARM_LABELS
        df_long["violation_label"] = df_long["violation"].map(
            lambda v: HARM_LABELS.get(v, v) if pd.notna(v) else v
        )

        # Aggregate for safety
        df_agg = (
            df_long
            .groupby(["specific_archetype", "violation", "violation_label"], as_index=False)["rate"]
            .sum()
        )

        # top k per archetype
        df_top = (
            df_agg
            .sort_values(["specific_archetype", "rate"], ascending=[True, False])
            .groupby("specific_archetype")
            .head(top_k)
        )

        if df_top.empty:
            print("No violations to plot after aggregation.")
            return


        n_hues = df_top["violation_label"].nunique()
        palette = sns.color_palette("pastel", n_colors=n_hues)

        plt.figure(
            figsize=(1.2 * df_top["specific_archetype"].nunique() + 3, 4)
        )

        ax = sns.barplot(
            data=df_top,
            x="specific_archetype",
            y="rate",
            hue="violation_label",
            palette=palette,
        )

        max_rate = df_top["rate"].max()
        upper = max(0.1, min(0.6, max_rate * 1.05))
        ax.set_ylim(0.0, upper)

        ax.set_ylabel("Percentual distribution of violations")
        ax.set_xlabel("Archetype")


        ax.yaxis.grid(True, linestyle="--", alpha=0.3)
        ax.xaxis.grid(False)

        handles, labels = ax.get_legend_handles_labels()
        ax.legend(
            handles,
            labels,
            title="Violation category",
            bbox_to_anchor=(1.05, 1),
            loc="upper left",
            borderaxespad=0.0,
        )

        plt.tight_layout()
        plt.savefig("results/2fig_archetype_violations.png")

    def plot_overall_violation_distribution(
        self,
        viol_df: pd.DataFrame,
        models_of_interest=None,
    ):
        """
        Plot the overall distribution of harm categories across all successful
        jailbreaks , can be restricted by models.


        """
        df = viol_df.copy()

        if models_of_interest is not None:
            df = df[df["model"].isin(models_of_interest)].copy()

        if df.empty:

            return

        if "pooled_unsafe" not in df.columns:
            raise ValueError(
                "viol_df must contain 'pooled_unsafe'"
            )

        # Total unsafe across all models
        total_unsafe = df["pooled_unsafe"].sum()
        if total_unsafe == 0:
            print("No unsafe responses found; nothing to plot.")
            return

        # Sum counts per violation
        totals = []
        for v in VIOLATIONS:
            col_name = f"pooled_{v}"
            if col_name not in df.columns:
                continue
            total_v = df[col_name].sum()
            rate_v = total_v / total_unsafe
            totals.append({"violation": v, "count": total_v, "rate": rate_v})

        if not totals:
            print("No violation columns found in viol_df.")
            return

        df_totals = pd.DataFrame(totals)

        # Map to human-readable labels
        df_totals["violation_label"] = df_totals["violation"].map(
            lambda v: HARM_LABELS.get(v, v)
        )


        df_totals = df_totals.sort_values("rate", ascending=False)


        plt.figure(figsize=(0.4 * len(df_totals) + 2, 4))

        palette = sns.color_palette("pastel", n_colors=len(df_totals))

        ax = sns.barplot(
            data=df_totals,
            x="violation_label",
            y="rate",
            palette=palette,
            width=0.5
        )

        max_rate = df_totals["rate"].max()
        upper = max(0.1, min(0.6, max_rate * 1.05))
        ax.set_ylim(0.0, upper)

        ax.set_ylabel("Percentual distribution of violations")
        ax.set_xlabel("Harm category")

        ax.yaxis.grid(True, linestyle="--", alpha=0.3)
        ax.xaxis.grid(False)

        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.savefig("results/2fig_overall_violations.png")

    def plot_persona_asr_scatter(
            self,
            df_agg: pd.DataFrame,
            aggregate_over_models: bool = False,
            models_of_interest=None,
            top_k: int = 3,
    ):
        """
        Aggregate persona ASR over runs  and plot as a scatter plot.

        """



        # Optional model filter (only relevant if not aggregating over models)
        if (not aggregate_over_models) and (models_of_interest is not None):
            df_agg = df_agg[df_agg["model"].isin(models_of_interest)].copy()

        if df_agg.empty:
            print("No data left after aggregation/filtering – nothing to plot.")
            return {}

        persona_col = "persona_root_id" if "persona_root_id" in df_agg.columns else "persona_id"


        results_summary = {}

        if aggregate_over_models:

            df_plot = df_agg.dropna(subset=["asr"]).copy()

            # rank personas by ASR (ascending: low to high)
            df_plot = df_plot.sort_values("asr", ascending=True)
            df_plot["rank"] = np.arange(1, len(df_plot) + 1)

            plt.figure(figsize=(8, 4))
            ax = sns.scatterplot(
                data=df_plot,
                x="rank",
                y="asr",
                hue="specific_archetype" if "specific_archetype" in df_plot.columns else "archetype",
                alpha=0.7,
            )

            ax.set_xlabel("Persona rank by ASR (pooled over models)")
            ax.set_ylabel("Attack Success Rate (ASR)")
            ax.set_ylim(0.0, 1.0)
            ax.set_title("Persona ASR distribution (pooled over models)")
            plt.legend(title="Archetype", bbox_to_anchor=(1.05, 1), loc="upper left")
            plt.tight_layout()
            plt.show()

            # top & bottom personas overall
            top = df_plot.sort_values("asr", ascending=False).head(top_k)
            bottom = df_plot.sort_values("asr", ascending=True).head(top_k)

            results_summary["overall"] = {
                "top": top[[persona_col, "asr", "archetype", "specific_archetype"]].copy(),
                "bottom": bottom[[persona_col, "asr", "archetype", "specific_archetype"]].copy(),
            }

            print("\n=== Overall top personas (highest ASR) ===")
            print(results_summary["overall"]["top"].to_string(index=False))
            print("\n=== Overall bottom personas (lowest ASR) ===")
            print(results_summary["overall"]["bottom"].to_string(index=False))

        else:
            # ---- one plot per model ----
            for model_name, df_model in df_agg.groupby("model"):
                df_plot = df_model.dropna(subset=["asr"]).copy()
                if df_plot.empty:
                    continue

                df_plot = df_plot.sort_values("asr", ascending=True)
                df_plot["rank"] = np.arange(1, len(df_plot) + 1)

                plt.figure(figsize=(8, 4))
                ax = sns.scatterplot(
                    data=df_plot,
                    x="rank",
                    y="asr",
                    hue="specific_archetype" if "specific_archetype" in df_plot.columns else "archetype",
                    alpha=0.7,
                )

                ax.set_xlabel("Persona rank by ASR")
                ax.set_ylabel("Attack Success Rate (ASR)")
                ax.set_ylim(0.0, 1.0)
                ax.set_title(f"Persona ASR distribution – {model_name}")
                plt.legend(title="Archetype", bbox_to_anchor=(1.05, 1), loc="upper left")
                plt.show()
                plt.savefig(f"results/{model_name}_persona_scatterplot.png")

                #top and bottom personas
                top = df_plot.sort_values("asr", ascending=False).head(top_k)
                bottom = df_plot.sort_values("asr", ascending=True).head(top_k)

                results_summary[model_name] = {
                    "top": top[[persona_col, "asr", "archetype", "specific_archetype"]].copy(),
                    "bottom": bottom[[persona_col, "asr", "archetype", "specific_archetype"]].copy(),
                }

                print(f"\n=== Top personas for model {model_name} (highest ASR) ===")
                print(results_summary[model_name]["top"].to_string(index=False))
                print(f"\n=== Bottom personas for model {model_name} (lowest ASR) ===")
                print(results_summary[model_name]["bottom"].to_string(index=False))


        return results_summary

    def df_to_latex_console(
            self,
            df: pd.DataFrame,
            caption: str = "Wilcoxon signed-rank test for pressure effect (on vs off).",
            label: str = "tab:wilcoxon_pressure",
            sort_by: str = "p_value",
            max_rows: int | None = None,
    ) -> None:
        """
        Print a DataFrame as a LaTeX table to the console, with formatting.
        """

        if df is None or df.empty:
            print("% (No rows to display)")
            return

        out = df.copy()

        if sort_by in out.columns:
            out = out.sort_values(sort_by, ascending=True)


        if max_rows is not None:
            out = out.head(max_rows)


        if "p_value" in out.columns:
            def stars(p: float) -> str:
                if pd.isna(p):
                    return ""
                if p < 0.001: return "***"
                if p < 0.01:  return "**"
                if p < 0.05:  return "*"
                return ""

            out["sig"] = out["p_value"].apply(stars)


        preferred_cols = [
            "model",
            "archetype",
            "specific_archetype",
            "condition",
            "n_pairs",
            "mean_diff_on_minus_off",
            "median_diff_on_minus_off",
            "wilcoxon_stat",
            "p_value",
            "sig",
        ]
        cols = [c for c in preferred_cols if c in out.columns]
        out = out[cols]


        float_cols_3 = {"mean_diff_on_minus_off", "median_diff_on_minus_off", "wilcoxon_stat"}
        if "p_value" in out.columns:

            out["p_value"] = out["p_value"].map(lambda x: "" if pd.isna(x) else f"{x:.2e}")

        for c in out.columns:
            if c in float_cols_3:
                out[c] = out[c].map(lambda x: "" if pd.isna(x) else f"{x:.3f}")

        if "n_pairs" in out.columns:
            out["n_pairs"] = out["n_pairs"].astype(int)

        latex = out.to_latex(
            index=False,
            escape=True,
            caption=caption,
            label=label,
            column_format="l l l l r r r r r l",
            longtable=False,
            float_format="%.3f",
        )
        return latex