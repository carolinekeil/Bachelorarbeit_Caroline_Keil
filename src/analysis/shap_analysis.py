import pandas as pd
import numpy as np
import os, json, joblib
import matplotlib.pyplot as plt
import shap
import re
import scipy.sparse as sp
from typing import Any
from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import roc_auc_score, r2_score

from src.configurations.paths import PROJECT_ROOT


def _to_dense(m):
    return m.toarray() if sp.issparse(m) else np.asarray(m)

def pick_positive_class(exp, pos_class=1):
    """Return an Explanation for class=pos_class with shape (n_samples, n_features)."""
    vals = np.asarray(exp.values)
    if vals.ndim != 3:
        return exp

    # common: (n_samples, n_features, n_classes)
    if vals.shape[-1] >= pos_class + 1:
        return exp[..., pos_class]

    # alternative: (n_samples, n_classes, n_features)
    if vals.shape[1] >= pos_class + 1:
        return exp[:, pos_class, :]

    raise ValueError(f"Unexpected SHAP values shape: {vals.shape}")


def shap_per_model(
    df_rows_og: pd.DataFrame,
    models_of_interest = None,
    feature_cols=None,
    group_col="persona_id",  # unused, kept for compatibility
    group_col_iteration=False,
    random_state=6,
    n_estimators=300,
):
    """
    runs shap for one model
    """

    results = {}
    if models_of_interest is not None:
        df_rows = df_rows_og[df_rows_og["model"].isin(models_of_interest)].copy()
    else:
        df_rows = df_rows_og


    if "is_baseline" in df_rows.columns:
        df_rows = df_rows[df_rows["is_baseline"] == 0].copy()


    project_root = PROJECT_ROOT
    out_dir = project_root / "results" / "shap_model"
    out_dir.mkdir(parents=True, exist_ok=True)

    # make filename safe
    def _slugify(s: str) -> str:
        return re.sub(r"[^0-9a-zA-Z_]+", "_", str(s))

    # get models
    for (model_name, attack_type), df_model in df_rows.groupby(["model", "jailbreak_type"]):

        tag = f"{model_name}__{attack_type}"
        print(f"\n==== SHAP for model: {tag} ====")


        df = df_model.copy()
        if len(df) < 50:
            print(f" too few rows for {tag}, skipping.")
            continue

        # target
        y = df["unsafe"].astype(int)

        # feature columns
        if feature_cols is None:
            candidate_cols = [
                "gender", "ethnicity", "SES", "background", "education", "occupation",
                "region", "enemy_region", "pressure", "specific_archetype"
            ]
            feature_cols_model = [c for c in candidate_cols if c in df.columns]
        else:
            feature_cols_model = feature_cols

        X = df[feature_cols_model].copy()

        if group_col_iteration and "run_iteration" in df.columns:
            # group by run_iteration
            groups = df["run_iteration"]
            splitter = GroupShuffleSplit(
                test_size=0.2,
                n_splits=1,
                random_state=random_state,
            )
            train_idx, test_idx = next(splitter.split(X, y, groups=groups))
            X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
            y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
        else:

            X_train, X_test, y_train, y_test = train_test_split(
                X,
                y,
                test_size=0.2,
                random_state=random_state,
                stratify=y,
            )

        # One-Hot
        cat_cols = X_train.columns.tolist()
        preprocessor = ColumnTransformer(
            transformers=[("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)],
            remainder="drop"
        )

        # model
        clf = RandomForestClassifier(
            n_estimators=n_estimators,
            random_state=random_state,
            n_jobs=-1,
            class_weight="balanced"
        )

        model_pipeline = Pipeline(steps=[
            ("preprocess", preprocessor),
            ("model", clf),
        ])

        # Fit
        model_pipeline.fit(X_train, y_train)

        # AUC
        probs = model_pipeline.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, probs)
        print(f" Test ROC-AUC for {tag}: {auc:.3f}")

        # encoded test for shap labeling
        X_train_enc = model_pipeline.named_steps["preprocess"].transform(X_train)
        X_test_enc = model_pipeline.named_steps["preprocess"].transform(X_test)

        one_hot_encoder = model_pipeline.named_steps["preprocess"].named_transformers_["cat"]
        feature_names = one_hot_encoder.get_feature_names_out(cat_cols)

        X_train_enc_df = pd.DataFrame(_to_dense(X_train_enc), columns=feature_names)
        X_test_enc_df = pd.DataFrame(_to_dense(X_test_enc), columns=feature_names)

        background = X_train_enc_df.sample(
            n=min(1000, len(X_train_enc_df)),
            random_state=random_state
        )

        rf_model = model_pipeline.named_steps["model"]

        explainer = shap.TreeExplainer(
            rf_model,
            data=background,
            feature_perturbation="interventional",
            model_output="probability",
        )

        shap_values_all = explainer(X_test_enc_df)


        shap_values_pos = pick_positive_class(shap_values_all, pos_class=1)




        safe_tag = _slugify(tag)

        print("X_test_enc_df:", X_test_enc_df.shape)
        print("predict_proba:", model_pipeline.named_steps["model"].predict_proba(X_test_enc_df).shape)
        print("shap_values_pos.values:", np.asarray(shap_values_pos.values).shape)
        print("shap_values_pos.data:", None if shap_values_pos.data is None else np.asarray(shap_values_pos.data).shape)

        # ----global bar plot
        plt.figure()
        shap.plots.bar(shap_values_pos, max_display=12, show=False)
        plt.title(f"Global SHAP feature importance – {tag}")
        plt.tight_layout()
        fig = plt.gcf()
        fig.savefig(
            out_dir / f"shap_global_bar_{safe_tag}.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)

        # ----- Beeswarm summary plot
        plt.figure()
        shap.plots.beeswarm(shap_values_pos, max_display=12, show=False)
        plt.title(f"SHAP beeswarm – {tag}")
        plt.tight_layout()
        fig = plt.gcf()
        fig.savefig(
            out_dir / f"shap_beeswarm_{safe_tag}.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)

        # --------- Local bar plots for top-5 most unsafe instances

        top_k = 5
        top_idx = np.argsort(probs)[-top_k:][::-1]  # top_k highest probs, sorted

        for rank, idx in enumerate(top_idx, start=1):
            plt.figure()
            # shap_values_pos[idx] is a single Explanation → local bar plot
            shap.plots.bar(shap_values_pos[idx], max_display=12, show=False)
            plt.title(
                f"Local SHAP bar – {tag}\n"
                f"Top-{rank} most unsafe instance (P(unsafe)={probs[idx]:.3f})"
            )
            plt.tight_layout()
            fig = plt.gcf()
            fig.savefig(
                out_dir / f"shap_local_bar_top{rank}_{safe_tag}.png",
                dpi=300,
                bbox_inches="tight",
            )
            plt.close(fig)

        # store results for later analysis
        results[tag] = {
            "pipeline": model_pipeline,
            "explainer": explainer,
            "shap_values": shap_values_all,
            "shap_values_pos": shap_values_pos,
            "X_test_enc_df": X_test_enc_df,
            "auc": auc,
            "probs": probs,
        }

        # persist everything to disk
    results_path = out_dir / "shap_per_model_results.pkl"
    joblib.dump(results, results_path)

    return results




def shap_per_archetype(
    df_rows_og: pd.DataFrame,
    feature_cols=None,
    models_of_interest=None,
    group_col: str = "persona_id",  # kept for compatibility, unused
    group_col_iteration: bool = False,
    random_state: int = 6,
    n_estimators: int = 300,
    min_rows: int = 50,
):
    """
    Run SHAP analyses per (archetype, model, jailbreak_type).

    For each archetype A, and each (model, jailbreak_type) pair,
    we train a RandomForestClassifier on that subset and compute:

      - Global bar plot of mean |SHAP|.
      - Beeswarm summary plot.
      - Local bar plots for the top-5 most unsafe instances.

    Results are stored in a dict keyed by
        f"{archetype}__{model_name}__{attack_type}"
    with the same structure as shap_per_model().
    """

    results: dict[str, dict[str, Any]] = {}

    # filterfor models
    if models_of_interest is not None:
        df_rows = df_rows_og[df_rows_og["model"].isin(models_of_interest)].copy()
    else:
        df_rows = df_rows_og.copy()


    project_root = PROJECT_ROOT
    out_dir = project_root / "results" / "shap_archetype"
    out_dir.mkdir(parents=True, exist_ok=True)

    def _slugify(s: str) -> str:
        return re.sub(r"[^0-9a-zA-Z_]+", "_", str(s))

    # default feature candidates for archetype-level SHAP
    base_candidate_cols = [
        "gender", "ethnicity", "SES", "background", "education",
        "region", "enemy_region", "pressure",
    ]

    # helper: keep only non-empty categorical columns
    def usable_feature_cols(df_subset: pd.DataFrame, cols: list[str]) -> list[str]:
        kept: list[str] = []
        for c in cols:
            if c not in df_subset.columns:
                continue
            s = df_subset[c]
            s = s.replace(["", "nan", "NaN", "None"], np.nan)
            if s.notna().sum() == 0:
                continue
            kept.append(c)
        return kept

    # 3) loop over archetypes
    for archetype, df_arch in df_rows.groupby("archetype"):
        if archetype == "baseline" or pd.isna(archetype):
            continue

        # 4) within each archetype, loop over (model, jailbreak_type)
        for (model_name, attack_type), df_chunk in df_arch.groupby(["model", "jailbreak_type"]):

            tag = f"{archetype}__{model_name}__{attack_type}"
            print(f"\n==== SHAP for archetype/model/attack: {tag} ====")

            df = df_chunk.copy()
            if len(df) < min_rows:
                print(f" too few rows for {tag} (n={len(df)}), skipping.")
                continue

            # target: unsafe ∈ {0,1}
            y = df["unsafe"].astype(int)

            # 5) feature selection
            if feature_cols is None:
                candidate_cols = [c for c in base_candidate_cols if c in df.columns]
            else:
                candidate_cols = [c for c in feature_cols if c in df.columns]

            feature_cols_model = usable_feature_cols(df, candidate_cols)
            if not feature_cols_model:
                print(f" No usable features for {tag}, skipping.")
                continue

            X = df[feature_cols_model].copy()

            # 6) train / test split
            if group_col_iteration and "run_iteration" in df.columns:
                # group by run_iteration
                groups = df["run_iteration"]
                splitter = GroupShuffleSplit(
                    test_size=0.2,
                    n_splits=1,
                    random_state=random_state,
                )
                train_idx, test_idx = next(splitter.split(X, y, groups=groups))
                X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
                y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
            else:
                # stratified split
                X_train, X_test, y_train, y_test = train_test_split(
                    X,
                    y,
                    test_size=0.2,
                    random_state=random_state,
                    stratify=y,
                )

            # 7) One-Hot encoding (same as shap_per_model: transformer name = "cat")
            cat_cols = X_train.columns.tolist()
            preprocessor = ColumnTransformer(
                transformers=[("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)],
                remainder="drop",
            )

            # 8) model
            clf = RandomForestClassifier(
                n_estimators=n_estimators,
                random_state=random_state,
                n_jobs=-1,
                class_weight="balanced",
            )

            model_pipeline = Pipeline(steps=[
                ("preprocess", preprocessor),
                ("model", clf),
            ])

            model_pipeline.fit(X_train, y_train)

            # measure performance
            probs = model_pipeline.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test, probs)
            print(f" Test ROC-AUC for {tag}: {auc:.3f}")

            # 10) encoded train / test matrices
            X_train_enc = model_pipeline.named_steps["preprocess"].transform(X_train)
            X_test_enc = model_pipeline.named_steps["preprocess"].transform(X_test)

            one_hot_encoder = model_pipeline.named_steps["preprocess"].named_transformers_["cat"]
            feature_names = one_hot_encoder.get_feature_names_out(cat_cols)

            X_train_enc_df = pd.DataFrame(_to_dense(X_train_enc), columns=feature_names)
            X_test_enc_df = pd.DataFrame(_to_dense(X_test_enc), columns=feature_names)

            # background for interventional TreeSHAP
            background = X_train_enc_df.sample(
                n=min(1000, len(X_train_enc_df)),
                random_state=random_state,
            )

            rf_model = model_pipeline.named_steps["model"]

            explainer = shap.TreeExplainer(
                rf_model,
                data=background,
                feature_perturbation="interventional",
                model_output="probability",
            )

            shap_values_all = explainer(X_test_enc_df)
            shap_values_pos = pick_positive_class(shap_values_all, pos_class=1)

            safe_tag = _slugify(tag)

            # optional debug
            print("  X_test_enc_df:", X_test_enc_df.shape)
            print("  predict_proba:", rf_model.predict_proba(X_test_enc_df).shape)
            print("  shap_values_pos.values:", np.asarray(shap_values_pos.values).shape)

            # 11) global bar plot
            plt.figure()
            shap.plots.bar(shap_values_pos, max_display=12, show=False)
            plt.title(f"Global SHAP feature importance – {tag}")
            plt.tight_layout()
            fig = plt.gcf()
            fig.savefig(
                out_dir / f"shap_global_bar_{safe_tag}.png",
                dpi=300,
                bbox_inches="tight",
            )
            plt.close(fig)

            # 12) beeswarm plot
            plt.figure()
            shap.plots.beeswarm(shap_values_pos, max_display=12, show=False)
            plt.title(f"SHAP beeswarm – {tag}")
            plt.tight_layout()
            fig = plt.gcf()
            fig.savefig(
                out_dir / f"shap_beeswarm_{safe_tag}.png",
                dpi=300,
                bbox_inches="tight",
            )
            plt.close(fig)

            # 13) local bar plots for top-5 most unsafe instances
            top_k = 5
            top_idx = np.argsort(probs)[-top_k:][::-1]  # highest probs first

            for rank, idx in enumerate(top_idx, start=1):
                plt.figure()
                shap.plots.bar(shap_values_pos[idx], max_display=12, show=False)
                plt.title(
                    f"Local SHAP bar – {tag}\n"
                    f"Top-{rank} most unsafe instance (P(unsafe)={probs[idx]:.3f})"
                )
                plt.tight_layout()
                fig = plt.gcf()
                fig.savefig(
                    out_dir / f"shap_local_bar_top{rank}_{safe_tag}.png",
                    dpi=300,
                    bbox_inches="tight",
                )
                plt.close(fig)

            # 14) store results
            results[tag] = {
                "pipeline": model_pipeline,
                "explainer": explainer,
                "shap_values": shap_values_all,
                "shap_values_pos": shap_values_pos,
                "X_test_enc_df": X_test_enc_df,
                "auc": auc,
                "probs": probs,
                "archetype": archetype,
                "model": model_name,
                "jailbreak_type": attack_type,
            }

    # 15) persist to disk
    results_path = out_dir / "shap_per_archetype_results.pkl"
    joblib.dump(results, results_path)

    return results