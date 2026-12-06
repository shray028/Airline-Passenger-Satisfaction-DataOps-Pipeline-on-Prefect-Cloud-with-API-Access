"""1.4 Exploratory Data Analysis: correlation, numeric/categorical associations,
binning, encoding and feature importance."""
import numpy as np
import pandas as pd
from prefect import task, get_run_logger
from prefect.cache_policies import NONE
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from config import (
    CATEGORICAL_COLS, CONTINUOUS_COLS, DATA_PROCESSED_DIR, EDA_SAMPLE_SIZE, NUMERIC_COLS,
    POSITIVE_CLASS, RANDOM_STATE, RATING_COLS, REPORTS_DIR, TARGET,
)
from tasks.utils import df_to_table_artifact


def _target01(df: pd.DataFrame) -> pd.Series:
    return (df[TARGET] == POSITIVE_CLASS).astype(int)


@task(name="correlation-analysis", cache_policy=NONE)
def correlation_analysis(df: pd.DataFrame) -> dict:
    """Pearson (linear) and Spearman (rank, suits 0-5 ordinal ratings) correlation
    matrices, correlation of every numeric feature with the target and the most
    strongly correlated feature pairs (multicollinearity check)."""
    logger = get_run_logger()
    data = df[NUMERIC_COLS].copy()
    data["satisfied"] = _target01(df)

    pearson = data.corr(method="pearson")
    spearman = data.corr(method="spearman")
    pearson.to_csv(REPORTS_DIR / "correlation_pearson.csv")
    spearman.to_csv(REPORTS_DIR / "correlation_spearman.csv")

    # Numeric vs binary target: point-biserial correlation (+ p-value)
    y = data["satisfied"]
    pb = pd.DataFrame(
        [(c, *stats.pointbiserialr(y, data[c])) for c in NUMERIC_COLS],
        columns=["feature", "point_biserial_r", "p_value"],
    ).set_index("feature").sort_values("point_biserial_r", key=np.abs, ascending=False)
    pb["spearman_rho"] = spearman.loc[pb.index, "satisfied"]
    pb.to_csv(REPORTS_DIR / "numeric_vs_target_correlation.csv")

    # Strongly correlated pairs (|r| >= 0.6)
    upper = pearson.drop(index="satisfied", columns="satisfied").where(
        np.triu(np.ones((len(NUMERIC_COLS),) * 2, dtype=bool), k=1))
    pairs = upper.stack().rename("pearson_r").reset_index()
    pairs.columns = ["feature_1", "feature_2", "pearson_r"]
    pairs = pairs[pairs.pearson_r.abs() >= 0.6].sort_values("pearson_r", key=np.abs, ascending=False)
    pairs.to_csv(REPORTS_DIR / "highly_correlated_pairs.csv", index=False)

    logger.info("Correlation with target (point-biserial):\n%s", pb.round(4).to_string())
    logger.info("Highly correlated feature pairs (|r|>=0.6):\n%s", pairs.round(3).to_string(index=False))
    df_to_table_artifact(pb, key="correlation-with-target", description="Numeric features vs satisfaction (point-biserial r, Spearman rho)")
    df_to_table_artifact(pairs.set_index("feature_1"), key="highly-correlated-pairs", description="Feature pairs with |Pearson r| >= 0.6")
    return {"pearson": pearson, "spearman": spearman, "target_corr": pb, "pairs": pairs}


def _cramers_v(x: pd.Series, y: pd.Series) -> tuple:
    table = pd.crosstab(x, y)
    chi2, p, dof, _ = stats.chi2_contingency(table)
    n = table.values.sum()
    r, k = table.shape
    v = np.sqrt((chi2 / n) / max(1, min(r - 1, k - 1)))
    return chi2, p, dof, v


@task(name="categorical-association", cache_policy=NONE)
def categorical_association(df: pd.DataFrame) -> pd.DataFrame:
    """Categorical vs categorical: Chi-square test of independence + Cramer's V
    for each categorical feature against the target and against each other."""
    logger = get_run_logger()
    rows = []
    for c in CATEGORICAL_COLS:
        chi2, p, dof, v = _cramers_v(df[c], df[TARGET])
        rate = df.groupby(c)[TARGET].apply(lambda s: (s == POSITIVE_CLASS).mean())
        rows.append({"feature": c, "chi2": chi2, "dof": dof, "p_value": p, "cramers_v": v,
                     "satisfaction_rate_by_level": "; ".join(f"{k}: {r:.1%}" for k, r in rate.items())})
    assoc = pd.DataFrame(rows).set_index("feature").sort_values("cramers_v", ascending=False)
    assoc.to_csv(REPORTS_DIR / "categorical_vs_target_chi2.csv")

    # Cramer's V matrix between all categorical columns (incl. target)
    cols = CATEGORICAL_COLS + [TARGET]
    mat = pd.DataFrame(index=cols, columns=cols, dtype=float)
    for a in cols:
        for b in cols:
            mat.loc[a, b] = 1.0 if a == b else _cramers_v(df[a], df[b])[3]
    mat.to_csv(REPORTS_DIR / "cramers_v_matrix.csv")

    # Numeric vs categorical: one-way ANOVA of each continuous feature across travel class
    anova = []
    for c in CONTINUOUS_COLS:
        groups = [g[c].values for _, g in df.groupby("travel_class")]
        f, p = stats.f_oneway(*groups)
        anova.append({"feature": c, "grouped_by": "travel_class", "F_stat": f, "p_value": p})
    pd.DataFrame(anova).to_csv(REPORTS_DIR / "anova_numeric_vs_class.csv", index=False)

    logger.info("Categorical vs target (Chi-square / Cramer's V):\n%s",
                assoc[["chi2", "p_value", "cramers_v"]].round(4).to_string())
    logger.info("Satisfaction rate by level:\n%s", assoc["satisfaction_rate_by_level"].to_string())
    df_to_table_artifact(assoc, key="categorical-association", description="Chi-square test and Cramer's V vs satisfaction")
    return assoc


@task(name="binning", cache_policy=NONE)
def binning(df: pd.DataFrame) -> pd.DataFrame:
    """Discretise continuous variables into business-meaningful bins and measure
    the satisfaction rate in each bin."""
    logger = get_run_logger()
    out = df.copy()
    out["age_group"] = pd.cut(out.age, bins=[0, 17, 29, 44, 59, 120],
                              labels=["<18", "18-29", "30-44", "45-59", "60+"])
    out["flight_haul"] = pd.cut(out.flight_distance, bins=[0, 800, 2000, np.inf],
                                labels=["short (<800mi)", "medium (800-2000mi)", "long (>2000mi)"])
    out["departure_delay_band"] = pd.cut(out.departure_delay_in_minutes, bins=[-1, 0, 15, 60, np.inf],
                                         labels=["on time", "1-15 min", "16-60 min", ">60 min"])
    # Equal-frequency (quantile) binning of the average service rating
    out["avg_service_rating"] = out[RATING_COLS].mean(axis=1)
    out["service_rating_quartile"] = pd.qcut(out.avg_service_rating, q=4, labels=["Q1 low", "Q2", "Q3", "Q4 high"])

    summary = []
    for b in ["age_group", "flight_haul", "departure_delay_band", "service_rating_quartile"]:
        g = out.groupby(b, observed=True)[TARGET].agg(
            passengers="size", satisfaction_rate=lambda s: (s == POSITIVE_CLASS).mean())
        for lvl, r in g.iterrows():
            summary.append({"binned_feature": b, "bin": str(lvl), "passengers": int(r.passengers),
                            "satisfaction_rate": float(r.satisfaction_rate)})
    summary = pd.DataFrame(summary)
    summary.to_csv(REPORTS_DIR / "binning_summary.csv", index=False)
    logger.info("Binning summary:\n%s", summary.round(3).to_string(index=False))
    df_to_table_artifact(summary.set_index("binned_feature"), key="binning-summary", description="Satisfaction rate per bin")
    return out


@task(name="encoding", cache_policy=NONE)
def encoding(df: pd.DataFrame) -> pd.DataFrame:
    """Label-encode the target, binary-encode 2-level categoricals, ordinal-encode
    travel class and one-hot encode the multi-level / binned categoricals."""
    logger = get_run_logger()
    enc = df.copy()
    enc["satisfied"] = _target01(enc)
    enc["gender_male"] = (enc.gender == "Male").astype(int)
    enc["loyal_customer"] = (enc.customer_type == "Loyal Customer").astype(int)
    enc["business_travel"] = (enc.type_of_travel == "Business travel").astype(int)
    enc["class_ordinal"] = enc.travel_class.map({"Eco": 0, "Eco Plus": 1, "Business": 2})
    one_hot_cols = ["travel_class"] + [c for c in ["age_group", "flight_haul", "departure_delay_band"] if c in enc]
    enc = pd.get_dummies(enc, columns=one_hot_cols, prefix=["class", "age", "haul", "delay"][:len(one_hot_cols)],
                         dtype=int)
    enc = enc.drop(columns=["gender", "customer_type", "type_of_travel", TARGET, "service_rating_quartile"],
                   errors="ignore")
    enc.to_csv(DATA_PROCESSED_DIR / "airline_encoded.csv", index=False)

    mapping = pd.DataFrame([
        {"column": "satisfaction", "method": "label", "mapping": "satisfied=1, neutral or dissatisfied=0"},
        {"column": "gender", "method": "binary", "mapping": "Male=1, Female=0"},
        {"column": "customer_type", "method": "binary", "mapping": "Loyal Customer=1, disloyal=0"},
        {"column": "type_of_travel", "method": "binary", "mapping": "Business travel=1, Personal=0"},
        {"column": "travel_class", "method": "ordinal + one-hot", "mapping": "Eco=0, Eco Plus=1, Business=2; class_* dummies"},
        {"column": "age_group / flight_haul / departure_delay_band", "method": "one-hot", "mapping": "one dummy per bin"},
    ]).set_index("column")
    mapping.to_csv(REPORTS_DIR / "encoding_map.csv")
    logger.info("Encoded dataset: %d rows x %d columns", *enc.shape)
    logger.info("Encoding map:\n%s", mapping.to_string())
    df_to_table_artifact(mapping, key="encoding-map", description="Encoding applied to categorical features")
    return enc


def _model_features(enc: pd.DataFrame) -> list:
    return NUMERIC_COLS + ["gender_male", "loyal_customer", "business_travel", "class_ordinal"]


@task(name="feature-importance", cache_policy=NONE)
def feature_importance(enc: pd.DataFrame) -> pd.DataFrame:
    """Random-Forest (Gini) importance + mutual information, computed on a
    stratified sample to keep each 2-minute run fast."""
    logger = get_run_logger()
    feats = _model_features(enc)
    n = min(EDA_SAMPLE_SIZE, len(enc))
    sample = enc if n == len(enc) else train_test_split(
        enc, train_size=n, stratify=enc["satisfied"], random_state=RANDOM_STATE)[0]
    X, y = sample[feats], sample["satisfied"]

    rf = RandomForestClassifier(n_estimators=150, max_depth=12, n_jobs=-1, random_state=RANDOM_STATE)
    rf.fit(X, y)
    mi = mutual_info_classif(X, y, discrete_features=[c not in CONTINUOUS_COLS for c in feats],
                             random_state=RANDOM_STATE)
    imp = pd.DataFrame({"rf_importance": rf.feature_importances_, "mutual_information": mi}, index=feats)
    imp.index.name = "feature"
    imp["rank_rf"] = imp.rf_importance.rank(ascending=False).astype(int)
    imp["rank_mi"] = imp.mutual_information.rank(ascending=False).astype(int)
    imp = imp.sort_values("rf_importance", ascending=False)
    imp.to_csv(REPORTS_DIR / "feature_importance.csv")
    logger.info("Feature importance (sample of %s rows):\n%s", f"{len(sample):,}", imp.round(4).to_string())
    df_to_table_artifact(imp, key="feature-importance", description="Random Forest importance and mutual information")
    return imp


@task(name="baseline-model", cache_policy=NONE)
def baseline_model(enc: pd.DataFrame) -> pd.DataFrame:
    """Sanity-check the engineered features with two baseline classifiers trained
    on Kaggle's train split and evaluated on its held-out test split."""
    logger = get_run_logger()
    feats = _model_features(enc)
    train, test = enc[enc.source_split == "train"], enc[enc.source_split == "test"]
    scaler = StandardScaler().fit(train[feats])
    models = {
        "logistic_regression": (LogisticRegression(max_iter=1000), True),
        "random_forest": (RandomForestClassifier(n_estimators=100, max_depth=16, n_jobs=-1,
                                                 random_state=RANDOM_STATE), False),
    }
    rows = []
    for name, (m, scale) in models.items():
        Xtr = scaler.transform(train[feats]) if scale else train[feats]
        Xte = scaler.transform(test[feats]) if scale else test[feats]
        m.fit(Xtr, train.satisfied)
        pred, proba = m.predict(Xte), m.predict_proba(Xte)[:, 1]
        rows.append({"model": name, "accuracy": accuracy_score(test.satisfied, pred),
                     "precision": precision_score(test.satisfied, pred), "recall": recall_score(test.satisfied, pred),
                     "f1": f1_score(test.satisfied, pred), "roc_auc": roc_auc_score(test.satisfied, proba),
                     "train_rows": len(train), "test_rows": len(test)})
    res = pd.DataFrame(rows).set_index("model")
    res.to_csv(REPORTS_DIR / "baseline_model_metrics.csv")
    logger.info("Baseline model metrics on held-out test split:\n%s", res.round(4).to_string())
    df_to_table_artifact(res, key="baseline-model-metrics", description="Held-out test metrics")
    return res
