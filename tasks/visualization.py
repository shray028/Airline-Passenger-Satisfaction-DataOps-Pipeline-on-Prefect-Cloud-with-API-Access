"""1.4 Visualisation: univariate and bivariate charts saved to outputs/plots."""
import matplotlib

matplotlib.use("Agg")  # headless - required on Prefect workers / CI runners
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from prefect import task, get_run_logger
from prefect.cache_policies import NONE

from config import (
    CATEGORICAL_COLS, CONTINUOUS_COLS, EDA_SAMPLE_SIZE, PLOTS_DIR, POSITIVE_CLASS, RANDOM_STATE,
    RATING_COLS, TARGET,
)
from tasks.utils import md_artifact

# ---- Visual system -----------------------------------------------------------
SAT, DIS = "#257de0", "#f47230"            # satisfied / neutral-or-dissatisfied
TARGET_COLORS = {POSITIVE_CLASS: SAT, "neutral or dissatisfied": DIS}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SEQ = LinearSegmentedColormap.from_list("seq_blue", ["#cce3fd", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"])
DIV = LinearSegmentedColormap.from_list("div", ["#e76624", "#f6a77f", "#efefef", "#84b9f3", "#1b64be"])

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight", "font.size": 10,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titleweight": "bold",
    "axes.titlesize": 11, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "figure.titleweight": "bold", "figure.titlesize": 13,
})


def _pretty(c: str) -> str:
    return c.replace("_", " ").capitalize()


def _save(fig, name: str, saved: list) -> None:
    path = PLOTS_DIR / name
    fig.savefig(path, facecolor="white")
    plt.close(fig)
    saved.append(name)


def _rate(df, col):
    return df.groupby(col, observed=True)[TARGET].apply(lambda s: (s == POSITIVE_CLASS).mean())


@task(name="univariate-plots", cache_policy=NONE)
def univariate_plots(df: pd.DataFrame) -> list:
    logger = get_run_logger()
    saved = []

    # 1. Target distribution
    counts = df[TARGET].value_counts()
    fig, ax = plt.subplots(figsize=(6, 3.6))
    bars = ax.bar(counts.index, counts.values, color=[TARGET_COLORS[k] for k in counts.index], width=0.55)
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}\n({v / counts.sum():.1%})", ha="center", va="bottom", color=INK)
    ax.set_title("Target distribution: passenger satisfaction"); ax.set_ylabel("Passengers")
    ax.set_ylim(0, counts.max() * 1.22)
    _save(fig, "01_target_distribution.png", saved)

    # 2. Categorical feature distributions
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    for ax, c in zip(axes.flat, CATEGORICAL_COLS):
        vc = df[c].value_counts()
        ax.bar(vc.index, vc.values, color=SAT, width=0.55)
        for i, v in enumerate(vc.values):
            ax.text(i, v, f"{v / len(df):.0%}", ha="center", va="bottom", color=INK2)
        ax.set_title(_pretty(c)); ax.set_ylabel("Passengers")
    fig.suptitle("Univariate: categorical feature distributions"); fig.tight_layout()
    _save(fig, "02_categorical_distributions.png", saved)

    # 3. Continuous histograms
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    for ax, c in zip(axes.flat, CONTINUOUS_COLS):
        data = df[c].dropna()
        is_delay = "delay" in c
        ax.hist(np.log1p(data) if is_delay else data, bins=40, color=SAT, edgecolor="white", linewidth=0.6)
        ax.axvline(np.log1p(data.median()) if is_delay else data.median(), color=INK, ls="--", lw=1.2,
                   label=f"median = {data.median():.0f}")
        ax.set_title(_pretty(c) + (" (log1p scale)" if is_delay else ""))
        ax.set_ylabel("Passengers"); ax.legend(loc="upper right")
    fig.suptitle("Univariate: continuous feature distributions"); fig.tight_layout()
    _save(fig, "03_continuous_histograms.png", saved)

    # 4. Box plots (outliers)
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.8))
    for ax, c in zip(axes, CONTINUOUS_COLS):
        ax.boxplot(df[c].dropna(), widths=0.5, patch_artist=True,
                   boxprops=dict(facecolor="#cce3fd", edgecolor=SAT), medianprops=dict(color=INK),
                   whiskerprops=dict(color=INK2), capprops=dict(color=INK2),
                   flierprops=dict(marker="o", markersize=2, markerfacecolor=DIS, markeredgecolor="none", alpha=0.3))
        ax.set_title(_pretty(c), fontsize=10); ax.set_xticks([])
    fig.suptitle("Univariate: box plots and IQR outliers"); fig.tight_layout()
    _save(fig, "04_continuous_boxplots.png", saved)

    # 5. Service-rating distributions (0-5)
    fig, axes = plt.subplots(4, 4, figsize=(13, 10))
    for ax, c in zip(axes.flat, RATING_COLS):
        vc = df[c].value_counts().reindex(range(6), fill_value=0)
        ax.bar(vc.index, vc.values, color=[GRID] + [SAT] * 5, width=0.7)
        ax.set_title(_pretty(c), fontsize=9.5); ax.set_xticks(range(6)); ax.tick_params(labelsize=8)
    for ax in axes.flat[len(RATING_COLS):]:
        ax.axis("off")
    fig.suptitle("Univariate: service rating distributions (0 = not applicable, grey)"); fig.tight_layout()
    _save(fig, "05_rating_distributions.png", saved)

    logger.info("Univariate plots saved: %s", saved)
    return saved


@task(name="bivariate-plots", cache_policy=NONE)
def bivariate_plots(df_binned: pd.DataFrame, corr: dict, assoc_matrix_path, importance: pd.DataFrame) -> list:
    logger = get_run_logger()
    df = df_binned
    saved = []

    # 6. Satisfaction rate by each categorical feature (100% stacked)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5))
    for ax, c in zip(axes.flat, CATEGORICAL_COLS):
        ct = pd.crosstab(df[c], df[TARGET], normalize="index")[["satisfied", "neutral or dissatisfied"]]
        left = np.zeros(len(ct))
        for col in ct.columns:
            ax.barh(ct.index, ct[col], left=left, color=TARGET_COLORS[col], height=0.55,
                    edgecolor="white", linewidth=2, label=col)
            left += ct[col].values
        for i, v in enumerate(ct["satisfied"]):
            if v >= 0.15:
                ax.text(v / 2, i, f"{v:.0%}", ha="center", va="center", color="white", fontweight="bold")
            else:  # too narrow for an inside label - place it on the orange segment
                ax.text(v + 0.02, i, f"{v:.0%} satisfied", ha="left", va="center", color="white", fontweight="bold")
        ax.set_xlim(0, 1); ax.set_title(f"Satisfaction by {_pretty(c).lower()}"); ax.grid(axis="y", visible=False)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axes.flat[0].legend(loc="upper center", bbox_to_anchor=(1.1, 1.32), ncol=2)
    fig.suptitle("Bivariate: categorical features vs satisfaction", y=1.04); fig.tight_layout()
    _save(fig, "06_satisfaction_by_categorical.png", saved)

    # 7. Continuous features by satisfaction (box plots)
    fig, axes = plt.subplots(1, 4, figsize=(13, 4))
    order = ["satisfied", "neutral or dissatisfied"]
    for ax, c in zip(axes, CONTINUOUS_COLS):
        data = [np.log1p(df.loc[df[TARGET] == k, c]) if "delay" in c else df.loc[df[TARGET] == k, c] for k in order]
        bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False, medianprops=dict(color=INK))
        for patch, k in zip(bp["boxes"], order):
            patch.set_facecolor(TARGET_COLORS[k]); patch.set_edgecolor(TARGET_COLORS[k]); patch.set_alpha(0.85)
        ax.set_xticks([1, 2], ["satisfied", "neutral/\ndissatisfied"])
        ax.set_title(_pretty(c) + (" (log1p)" if "delay" in c else ""), fontsize=10)
    fig.suptitle("Bivariate: continuous features by satisfaction"); fig.tight_layout()
    _save(fig, "07_continuous_by_satisfaction.png", saved)

    # 8. Mean service rating by satisfaction
    means = df.groupby(TARGET)[RATING_COLS].mean().T
    means = means.sort_values("satisfied")
    fig, ax = plt.subplots(figsize=(9, 7))
    y = np.arange(len(means))
    ax.barh(y + 0.2, means["satisfied"], height=0.38, color=SAT, label="satisfied")
    ax.barh(y - 0.2, means["neutral or dissatisfied"], height=0.38, color=DIS, label="neutral or dissatisfied")
    ax.set_yticks(y, [_pretty(c) for c in means.index]); ax.set_xlim(0, 5); ax.set_xlabel("Mean rating (0-5)")
    ax.grid(axis="y", visible=False); ax.legend(loc="lower right")
    ax.set_title("Bivariate: mean service rating by satisfaction")
    _save(fig, "08_mean_rating_by_satisfaction.png", saved)

    # 9. Departure vs arrival delay scatter (sample)
    s = df.sample(min(EDA_SAMPLE_SIZE, len(df)), random_state=RANDOM_STATE)
    r = df["departure_delay_in_minutes"].corr(df["arrival_delay_in_minutes"])
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for k in order[::-1]:
        part = s[s[TARGET] == k]
        ax.scatter(part.departure_delay_in_minutes, part.arrival_delay_in_minutes, s=8, alpha=0.35,
                   color=TARGET_COLORS[k], edgecolors="none", label=k)
    ax.set_xscale("symlog"); ax.set_yscale("symlog")
    ax.set_xlabel("Departure delay (min, symlog)"); ax.set_ylabel("Arrival delay (min, symlog)")
    ax.set_title(f"Departure vs arrival delay (Pearson r = {r:.3f})"); ax.legend(markerscale=2)
    _save(fig, "09_departure_vs_arrival_delay.png", saved)

    # 10. Pearson correlation heatmap
    pear = corr["pearson"]
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(pear.values, cmap=DIV, vmin=-1, vmax=1)
    labels = [_pretty(c) for c in pear.columns]
    ax.set_xticks(range(len(labels)), labels, rotation=60, ha="right", fontsize=8.5)
    ax.set_yticks(range(len(labels)), labels, fontsize=8.5); ax.grid(False)
    for i in range(len(pear)):
        for j in range(len(pear)):
            v = pear.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5, color="white" if abs(v) > 0.6 else INK)
    fig.colorbar(im, ax=ax, fraction=0.04, label="Pearson r")
    ax.set_title("Correlation matrix (Pearson) incl. satisfied = 1")
    _save(fig, "10_correlation_heatmap.png", saved)

    # 11. Cramer's V heatmap (categorical associations)
    cv = pd.read_csv(assoc_matrix_path, index_col=0)
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cv.values, cmap=SEQ, vmin=0, vmax=1)
    lab = [_pretty(c) for c in cv.columns]
    ax.set_xticks(range(len(lab)), lab, rotation=35, ha="right"); ax.set_yticks(range(len(lab)), lab); ax.grid(False)
    for i in range(len(cv)):
        for j in range(len(cv)):
            ax.text(j, i, f"{cv.values[i, j]:.2f}", ha="center", va="center",
                    color="white" if cv.values[i, j] > 0.5 else INK)
    fig.colorbar(im, ax=ax, fraction=0.045, label="Cramer's V")
    ax.set_title("Categorical association (Cramer's V)")
    _save(fig, "11_cramers_v_heatmap.png", saved)

    # 12. Satisfaction rate per bin
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, b in zip(axes.flat, ["age_group", "flight_haul", "departure_delay_band", "service_rating_quartile"]):
        rate = _rate(df, b)
        ax.bar([str(i) for i in rate.index], rate.values, color=SAT, width=0.6)
        for i, v in enumerate(rate.values):
            ax.text(i, v + 0.01, f"{v:.0%}", ha="center", color=INK)
        ax.set_ylim(0, max(1.0, rate.max() + 0.1)); ax.set_title(f"Satisfaction rate by {_pretty(b).lower()}")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0)); ax.tick_params(axis="x", labelsize=8.5)
    fig.suptitle("Binning: satisfaction rate per bin"); fig.tight_layout()
    _save(fig, "12_satisfaction_rate_by_bins.png", saved)

    # 13. Feature importance
    imp = importance.sort_values("rf_importance")
    fig, axes = plt.subplots(1, 2, figsize=(13, 7), sharey=True)
    axes[0].barh([_pretty(c) for c in imp.index], imp.rf_importance, color=SAT, height=0.65)
    axes[0].set_title("Random Forest (Gini) importance")
    axes[1].barh([_pretty(c) for c in imp.index], imp.mutual_information, color="#1757ac", height=0.65)
    axes[1].set_title("Mutual information with satisfaction")
    for ax in axes:
        ax.grid(axis="y", visible=False)
    fig.suptitle("Feature importance"); fig.tight_layout()
    _save(fig, "13_feature_importance.png", saved)

    # 14. Multivariate: satisfaction rate by class x type of travel
    pv = df.pivot_table(index="travel_class", columns="type_of_travel", values=TARGET,
                        aggfunc=lambda s: (s == POSITIVE_CLASS).mean())
    fig, ax = plt.subplots(figsize=(6.5, 4))
    im = ax.imshow(pv.values, cmap=SEQ, vmin=0, vmax=1)
    ax.set_xticks(range(pv.shape[1]), pv.columns); ax.set_yticks(range(pv.shape[0]), pv.index); ax.grid(False)
    for i in range(pv.shape[0]):
        for j in range(pv.shape[1]):
            ax.text(j, i, f"{pv.values[i, j]:.0%}", ha="center", va="center",
                    color="white" if pv.values[i, j] > 0.5 else INK, fontweight="bold")
    fig.colorbar(im, ax=ax, fraction=0.045, label="Satisfaction rate")
    ax.set_title("Satisfaction rate: class x type of travel")
    _save(fig, "14_satisfaction_class_x_travel.png", saved)

    logger.info("Bivariate / multivariate plots saved: %s", saved)
    return saved


@task(name="publish-run-report", cache_policy=NONE)
def publish_run_report(metrics: dict) -> str:
    """Markdown report shown on the Prefect Cloud dashboard (Artifacts tab)."""
    m = metrics
    top_feats = "\n".join(f"| {i + 1} | {f} | {v:.3f} |" for i, (f, v) in enumerate(m["top_features"]))
    top_corr = "\n".join(f"| {f} | {v:+.3f} |" for f, v in m["top_correlations"])
    md = f"""# Airline Passenger Satisfaction - DataOps run report

**Run started:** {m['started_at']}  |  **Duration:** {m['duration_s']:.1f}s  |  **Status:** Completed

## Data health
| Metric | Value |
|---|---|
| Rows ingested | {m['rows']:,} |
| Columns | {m['columns']} |
| Missing cells before imputation | {m['missing_before']:,} |
| Missing cells after imputation | {m['missing_after']:,} |
| Quality gates evaluated / warnings | {m['checks']} / {m['warnings']} |
| Satisfied share | {m['satisfied_share']:.1%} |

## Top features (Random Forest importance)
| Rank | Feature | Importance |
|---|---|---|
{top_feats}

## Strongest correlations with satisfaction
| Feature | Point-biserial r |
|---|---|
{top_corr}

## Baseline model (held-out test split)
Random Forest accuracy **{m['rf_accuracy']:.3f}**, ROC-AUC **{m['rf_auc']:.3f}**; Logistic Regression accuracy **{m['lr_accuracy']:.3f}**.

Charts generated this run: {m['n_plots']} (saved under `outputs/plots/`).
"""
    md_artifact("pipeline-run-report", md, "Summary of the latest pipeline run")
    return md
