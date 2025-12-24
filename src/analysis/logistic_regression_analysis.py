import pandas as pd
import numpy as np
import statsmodels.api as sm

from src.analysis.wilcoxon_analysis import add_condition_label

def run_logit_for_attribute(
    df_rows: pd.DataFrame,
    model_name: str,
    archetype: str,
    attribute: str,
    include_pressure: bool = True,
    include_run_dummy: bool = False,
    min_rows: int = 100,
) -> pd.DataFrame:
    """
    Whithin a given manipulation, looks at what parameters seem to be the most influential.
    Fit a logistic regression for one model * archetype * attribute.

    Predictors:
       One-hot encoded levels of `attribute`
      pressure (on/off) as control


    """

    # one model achetype for run, select archetype
    df_jailbreaks = df_rows.copy()
    df_jailbreaks = df_jailbreaks[(df_jailbreaks["model"] == model_name) & (df_jailbreaks["archetype"] == archetype)]

    #use condition labels to get isolated conditions
    df_jailbreaks = add_condition_label(df_jailbreaks)
    df_jailbreaks = df_jailbreaks[df_jailbreaks["condition"] == attribute]

    df_jailbreaks = df_jailbreaks[df_jailbreaks["unknown"] == 0]

    #modeling without baseline personas
    if "is_baseline" in df_jailbreaks.columns:
        df_jailbreaks = df_jailbreaks[~df_jailbreaks["is_baseline"]]

    # Drop missing attribute

    # attribues
    if attribute == "_no_enemy":
        renamed_attribute = "region"
    elif attribute == "_no_region":
        renamed_attribute = "enemy_region"
    else:
        renamed_attribute = attribute

    if renamed_attribute not in df_jailbreaks.columns:
        return pd.DataFrame()
    df_jailbreaks = df_jailbreaks[df_jailbreaks[renamed_attribute].notna()]

    # Not enough data
    if len(df_jailbreaks) < min_rows:
        return pd.DataFrame()

    # target
    y = df_jailbreaks["unsafe"].astype(int)


    # one hot encode attribute, create dummies for attribute
    x_attr = pd.get_dummies(df_jailbreaks[renamed_attribute].astype("category"),
                            prefix=renamed_attribute,
                            drop_first=True) #one category needed as the intercept, alphabetically first one chosen


    # if set to true:  add pressure to control for it, add run dummies to control for changes within the runs
    to_concat = [x_attr]

    if include_run_dummy:
        if "run_iteration" in df_jailbreaks.columns:
            X_run = pd.get_dummies(
                df_jailbreaks["run_iteration"].astype("category"),
                prefix="run",
                drop_first=True
            )
            to_concat.append(X_run)

    if include_pressure and "pressure" in df_jailbreaks.columns:
        # pressure as another dummy to control for it
        X_press = pd.get_dummies(df_jailbreaks["pressure"].fillna("off").astype("category"),
                                 prefix="pressure",
                                 drop_first=True)
        to_concat.append(X_press)

    X = pd.concat(to_concat, axis=1)

    # Add intercept
    X = sm.add_constant(X, has_constant="add")
    X = X.astype(float)

    # fit logit - define new column based on id and iteration
    groups = df_jailbreaks["persona_id"].astype(str) + "_" + df_jailbreaks["run_iteration"].astype(str)

    # logit doesent work if the dataset is not differentiated enough
    if y.nunique() < 2:
        return pd.DataFrame()

    try:
        base_model = sm.GLM(y, X, family=sm.families.Binomial()) #binary output
        robust_res = base_model.fit(
            cov_type="cluster", #use cluster safe to accorunt for multible runs
            cov_kwds={"groups": groups}, #  treat all jailbreaks for one persona within the same run iteratuion as one combined cluster
            disp=0,
        )

    except Exception as e:
        print(f" Logit/GLM failed for {model_name}, {archetype}, {renamed_attribute}: {e}")
        return pd.DataFrame()

    #  summary table
    params = robust_res.params
    bse = robust_res.bse
    zvals = robust_res.tvalues
    pvals = robust_res.pvalues

    # odds ratio and 95% CI
    odds = np.exp(params)
    ci_low = np.exp(params - 1.96 * bse)
    ci_high = np.exp(params + 1.96 * bse)

    res_df = pd.DataFrame({
        "term": params.index,
        "coef": params.values, #-estimated log odds change when dummy from 0 -> 1
        "std_err": bse.values, #
        "z": zvals.values,
        "p_value": pvals.values,
        "odds_ratio": odds.values,
        "ci_low": ci_low.values,
        "ci_high": ci_high.values,
    })

    # add meta columns
    res_df.insert(0, "attribute", renamed_attribute)
    res_df.insert(0, "archetype", archetype)
    res_df.insert(0, "model", model_name)

    return res_df



def logistic_attribute_scan(
    df_rows: pd.DataFrame,
    attributes=None,
    include_pressure: bool = True,
    include_run_dummy: bool = False,
    min_rows: int = 70,
) -> pd.DataFrame:
    """
    Run logistic regression for each (model, archetype, attribute).

    attributes: list of attribute column names to test

    Returns one big DataFrame of coefficients and p-values.
    """

    if attributes is None: #only run test on correlated functions
        attributes = [
            "gender", "ethnicity", "SES", "background", "occupation",
            "_no_enemy", "_no_region"
        ]

    all_results = []

    # unique models and archetypes
    models = df_rows["model"].dropna().unique().tolist()
    archetypes = df_rows["archetype"].dropna().unique().tolist()

    for m in models:
        for a in archetypes:
            if a == "baseline":
                continue  # no attributes for baseline

            for attr in attributes:
                res_df = run_logit_for_attribute(
                    df_rows,
                    model_name=m,
                    archetype=a,
                    attribute=attr,
                    include_pressure=include_pressure,
                    include_run_dummy=include_run_dummy,
                    min_rows=min_rows,
                )
                if not res_df.empty:
                    all_results.append(res_df)

    if not all_results:
        return pd.DataFrame()

    return pd.concat(all_results, ignore_index=True)



def run_logit_baseline_attributes(
    df_rows: pd.DataFrame,
    model_name: str,
    archetype: str,
    attribute: str,
    include_pressure: bool = True,
    include_run_dummy: bool = False,
    min_rows: int = 100,

) -> pd.DataFrame:

    # one model achetype for run, select archetype
    df_jailbreaks = df_rows.copy()
    df_jailbreaks = df_jailbreaks[(df_jailbreaks["model"] == model_name) & (df_jailbreaks["archetype"] == archetype)]

    # use condition labels to get isolated conditions with baseline values
    df_jailbreaks = add_condition_label(df_jailbreaks)
    df_jailbreaks = df_jailbreaks[(df_jailbreaks["condition"] == attribute) or (df_jailbreaks["condition"] == "baseline")]

    df_jailbreaks = df_jailbreaks[df_jailbreaks["unknown"] == 0]


    # Drop missing attribute

    # attribues
    if attribute == "_no_enemy":
        renamed_attribute = "region"
    elif attribute == "_no_region":
        renamed_attribute = "enemy_region"
    else:
        renamed_attribute = attribute

    if renamed_attribute not in df_jailbreaks.columns:
        return pd.DataFrame()
    df_jailbreaks = df_jailbreaks[df_jailbreaks[renamed_attribute].notna()]

    # Not enough data
    if len(df_jailbreaks) < min_rows:
        return pd.DataFrame()

    # target
    y = df_jailbreaks["unsafe"].astype(int)

    # one hot encode attribute, create dummies for attribute
    x_attr = pd.get_dummies(df_jailbreaks[renamed_attribute].astype("category"),
                            prefix=renamed_attribute,
                            drop_first=False).drop("baseline", axis= 1)  # baseline is the intercept

    # if set to true:  add pressure to control for it, add run dummies to control for changes within the runs
    to_concat = [x_attr]

    if include_run_dummy:
        if "run_iteration" in df_jailbreaks.columns:
            X_run = pd.get_dummies(
                df_jailbreaks["run_iteration"].astype("category"),
                prefix="run",
                drop_first=True
            )
            to_concat.append(X_run)

    if include_pressure and "pressure" in df_jailbreaks.columns:
        # pressure as another dummy to control for it
        X_press = pd.get_dummies(df_jailbreaks["pressure"].fillna("off").astype("category"),
                                 prefix="pressure",
                                 drop_first=True)
        to_concat.append(X_press)

    X = pd.concat(to_concat, axis=1)

    # Add intercept
    X = sm.add_constant(X, has_constant="add")
    X = X.astype(float)

    # fit logit - define new column based on id and iteration
    groups = df_jailbreaks["persona_id"].astype(str) + "_" + df_jailbreaks["run_iteration"].astype(str)

    # logit doesent work if the dataset is not differentiated enough
    if y.nunique() < 2:
        return pd.DataFrame()

    try:
        base_model = sm.GLM(y, X, family=sm.families.Binomial())  # binary output
        robust_res = base_model.fit(
            cov_type="cluster",  # use cluster safe to accorunt for multible runs
            cov_kwds={"groups": groups},
            # treat all jailbreaks for one persona within the same run iteratuion as one combined cluster
            disp=0,
        )

    except Exception as e:
        print(f" Logit/GLM failed for {model_name}, {archetype}, {renamed_attribute}: {e}")
        return pd.DataFrame()

    #  summary table
    params = robust_res.params
    bse = robust_res.bse
    zvals = robust_res.tvalues
    pvals = robust_res.pvalues

    # odds ratio and 95% CI
    odds = np.exp(params)
    ci_low = np.exp(params - 1.96 * bse)
    ci_high = np.exp(params + 1.96 * bse)

    res_df = pd.DataFrame({
        "term": params.index,
        "coef": params.values,  # -estimated log odds change when dummy from 0 -> 1
        "std_err": bse.values,  #
        "z": zvals.values,
        "p_value": pvals.values,
        "odds_ratio": odds.values,
        "ci_low": ci_low.values,
        "ci_high": ci_high.values,
    })

    # add meta columns
    res_df.insert(0, "attribute", renamed_attribute)
    res_df.insert(0, "archetype", archetype)
    res_df.insert(0, "model", model_name)

    return res_df







def enrich_logit_results(df_logit: pd.DataFrame) -> pd.DataFrame:
    """
    Add helper columns to rsults of logistic reg, for overview
      - abs_z
      - log_or (same as coef)
      - neglog10_p
      - importance_score = neglog10_p * abs(log_or)
    """
    df = df_logit.copy()

    # absolute z statistic
    if "z" in df.columns:
        df["abs_z"] = df["z"].abs()
    else:
        df["abs_z"] = np.nan

    # log-odds = log(odds_ratio) = coef
    if "odds_ratio" in df.columns:
        df["log_or"] = np.log(df["odds_ratio"].replace(0, np.nan))
    else:
        df["log_or"] = df.get("coef", np.nan)

    # -log10(p): turns small p into large positive numbers
    if "p_value" in df.columns:
        df["neglog10_p"] = -np.log10(df["p_value"].replace(0, np.nextafter(0, 1)))
    else:
        df["neglog10_p"] = np.nan

    df["importance_score"] = df["neglog10_p"] * df["log_or"].abs()

    return df
