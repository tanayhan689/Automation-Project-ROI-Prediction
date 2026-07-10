"""
visualize.py
============
Reusable plotting functions for the ROI prediction project.
All functions return matplotlib Figure objects so callers can
save or display them as needed.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import seaborn as sns
from typing import Optional

# ── Global style ───────────────────────────────────────────────────────────────

PALETTE = {
    "primary":   "#1A237E",   # deep indigo
    "secondary": "#1565C0",   # blue
    "accent":    "#00ACC1",   # cyan
    "success":   "#2E7D32",
    "warning":   "#F57F17",
    "danger":    "#C62828",
    "light":     "#E3F2FD",
    "neutral":   "#546E7A",
}

MODEL_COLORS = {
    "Ridge Regression":   "#5C6BC0",
    "Random Forest":      "#00ACC1",
    "Gradient Boosting":  "#1A237E",
}


def _apply_base_style():
    plt.rcParams.update({
        "figure.dpi":          130,
        "font.family":         "DejaVu Sans",
        "axes.spines.top":     False,
        "axes.spines.right":   False,
        "axes.grid":           True,
        "grid.alpha":          0.25,
        "axes.labelsize":      11,
        "axes.titlesize":      12,
        "axes.titleweight":    "bold",
        "legend.framealpha":   0.85,
    })


_apply_base_style()


# ── EDA plots ──────────────────────────────────────────────────────────────────

def plot_target_distribution(df: pd.DataFrame, target: str = "roi_percent") -> plt.Figure:
    """Histogram + KDE + box of the target variable."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    # Histogram + KDE
    ax = axes[0]
    ax.hist(df[target], bins=60, color=PALETTE["secondary"], edgecolor="white", alpha=0.85, density=True)
    df[target].plot.kde(ax=ax, color=PALETTE["primary"], linewidth=2.5)
    ax.axvline(df[target].mean(),   color=PALETTE["danger"],  ls="--", lw=2, label=f"Mean  {df[target].mean():.1f}%")
    ax.axvline(df[target].median(), color=PALETTE["warning"], ls="--", lw=2, label=f"Median {df[target].median():.1f}%")
    ax.set_xlabel("ROI (%)")
    ax.set_ylabel("Density")
    ax.set_title("A  ROI Distribution")
    ax.legend()

    # Box per automation type (top 8 by count)
    ax2 = axes[1]
    top8 = df["automation_type"].value_counts().head(8).index
    data = [df[df["automation_type"] == t][target].values for t in top8]
    bp = ax2.boxplot(data, labels=[t.replace(" ", "\n") for t in top8],
                     patch_artist=True, medianprops={"color": "white", "linewidth": 2})
    colors = plt.cm.Blues(np.linspace(0.35, 0.85, 8))
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
    ax2.set_title("B  ROI by Automation Type (Top 8)")
    ax2.set_ylabel("ROI (%)")
    ax2.tick_params(axis="x", labelsize=7.5)

    fig.suptitle("Target Variable — ROI Distribution", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout()
    return fig


def plot_feature_correlations(df: pd.DataFrame, numeric_cols: list) -> plt.Figure:
    """Lower-triangle correlation heatmap."""
    fig, ax = plt.subplots(figsize=(11, 8))
    corr  = df[numeric_cols].corr()
    mask  = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, linewidths=0.5, annot_kws={"size": 8}, ax=ax,
                cbar_kws={"shrink": 0.7, "label": "Pearson r"})
    ax.set_title("Feature Correlation Matrix", fontsize=13, fontweight="bold")
    ax.tick_params(labelsize=9)
    plt.tight_layout()
    return fig


def plot_roi_by_category(df: pd.DataFrame) -> plt.Figure:
    """Mean ROI heatmap: industry × automation_type."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))

    # Mean ROI by industry (horizontal bar)
    ax = axes[0]
    ind_roi = df.groupby("industry")["roi_percent"].mean().sort_values()
    colors  = [PALETTE["danger"] if v > 200 else PALETTE["secondary"] for v in ind_roi]
    ax.barh(ind_roi.index, ind_roi.values, color=colors, edgecolor="white", height=0.7)
    ax.axvline(df["roi_percent"].mean(), color=PALETTE["neutral"], ls="--", lw=1.5, label="Overall mean")
    ax.set_title("A  Mean ROI by Industry")
    ax.set_xlabel("Mean ROI (%)")
    ax.legend(fontsize=9)
    ax.tick_params(axis="y", labelsize=8)

    # Mean ROI by AI-enabled × cloud
    ax2 = axes[1]
    pivot = df.pivot_table(
        index="ai_enabled", columns="cloud_deployment",
        values="roi_percent", aggfunc="mean"
    )
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="YlOrRd",
                linewidths=1, ax=ax2, cbar_kws={"label": "Mean ROI (%)"})
    ax2.set_title("B  Mean ROI — AI-Enabled × Cloud Deployment")
    ax2.set_xlabel("Cloud Deployment")
    ax2.set_ylabel("AI Enabled")

    plt.suptitle("ROI Patterns Across Categories", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    return fig


# ── Model evaluation plots ─────────────────────────────────────────────────────

def plot_model_comparison(cv_results: pd.DataFrame) -> plt.Figure:
    """Bar chart comparing MAE, RMSE and R² across models."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    metrics   = [("MAE", "MAE_std"), ("RMSE", "RMSE_std"), ("R2", "R2_std")]
    titles    = ["Mean Absolute Error ↓", "RMSE ↓", "R² Score ↑"]
    best_fn   = [min, min, max]

    for ax, (metric, std_col), title, best in zip(axes, metrics, titles, best_fn):
        vals   = cv_results[metric].values
        stds   = cv_results[std_col].values
        models = cv_results["Model"].values
        best_v = best(vals)
        colors = [PALETTE["primary"] if v == best_v else PALETTE["accent"] for v in vals]
        bars   = ax.bar(range(len(models)), vals, color=colors, edgecolor="white", width=0.6)
        ax.errorbar(range(len(models)), vals, yerr=stds, fmt="none",
                    ecolor="black", capsize=5, linewidth=1.5)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + stds[list(vals).index(val)] * 1.1,
                    f"{val:.3f}", ha="center", fontsize=9, fontweight="bold")
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([m.replace(" ", "\n") for m in models], fontsize=8.5)
        ax.set_title(title)
        ax.set_ylabel(metric)

    star = mpatches.Patch(color=PALETTE["primary"], label="Best model")
    other = mpatches.Patch(color=PALETTE["accent"], label="Other models")
    fig.legend(handles=[star, other], loc="upper right", fontsize=9)
    fig.suptitle("5-Fold Cross-Validation Model Comparison", fontsize=13, fontweight="bold", y=1.03)
    plt.tight_layout()
    return fig


def plot_actual_vs_predicted(y_test: np.ndarray, y_pred: np.ndarray,
                              model_name: str = "Best Model") -> plt.Figure:
    """Scatter: actual vs. predicted with residual histogram."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Scatter
    ax = axes[0]
    ax.scatter(y_test, y_pred, alpha=0.3, s=8, color=PALETTE["secondary"], edgecolors="none")
    lims = [min(y_test.min(), y_pred.min()) - 5, max(y_test.max(), y_pred.max()) + 5]
    ax.plot(lims, lims, "--", color=PALETTE["danger"], linewidth=2, label="Perfect prediction")
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel("Actual ROI (%)");  ax.set_ylabel("Predicted ROI (%)")
    ax.set_title(f"A  Actual vs Predicted — {model_name}")
    ax.legend(fontsize=9)

    from sklearn.metrics import r2_score, mean_absolute_error
    r2  = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    ax.text(0.05, 0.92, f"R² = {r2:.3f}\nMAE = {mae:.2f}%",
            transform=ax.transAxes, fontsize=10,
            bbox=dict(boxstyle="round,pad=0.4", facecolor="white", alpha=0.8))

    # Residuals histogram
    ax2 = axes[1]
    residuals = y_pred - y_test
    ax2.hist(residuals, bins=60, color=PALETTE["accent"], edgecolor="white", alpha=0.85)
    ax2.axvline(0, color=PALETTE["danger"], linewidth=2, linestyle="--")
    ax2.axvline(residuals.mean(), color=PALETTE["warning"], linewidth=1.5,
                linestyle=":", label=f"Mean error: {residuals.mean():.2f}%")
    ax2.set_xlabel("Residual (Predicted − Actual)");  ax2.set_ylabel("Count")
    ax2.set_title("B  Residual Distribution")
    ax2.legend(fontsize=9)

    fig.suptitle("Model Performance on Test Set", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    return fig


def plot_feature_importance(importance_df: pd.DataFrame, top_n: int = 20) -> plt.Figure:
    """Horizontal bar chart of top-N most important features."""
    top = importance_df.head(top_n).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, max(5, top_n * 0.38)))

    colors = plt.cm.Blues(np.linspace(0.35, 0.9, len(top)))
    bars = ax.barh(top["feature"], top["importance"], color=colors, edgecolor="white", height=0.7)

    # Annotate values
    for bar, val in zip(bars, top["importance"]):
        ax.text(bar.get_width() + top["importance"].max() * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=8)

    ax.set_xlabel("Feature Importance Score")
    ax.set_title(f"Top {top_n} Most Important Features for ROI Prediction",
                 fontsize=12, fontweight="bold")
    ax.set_xlim(0, top["importance"].max() * 1.18)
    plt.tight_layout()
    return fig


def plot_roi_segments(df: pd.DataFrame, pred_col: str = "predicted_roi") -> plt.Figure:
    """Bubble chart for predicted ROI by industry and automation type."""
    fig, ax = plt.subplots(figsize=(13, 6))

    summary = df.groupby(["industry", "automation_type"]).agg(
        mean_roi=(pred_col, "mean"),
        count=("project_id", "count"),
    ).reset_index()

    sc = ax.scatter(
        summary["automation_type"], summary["industry"],
        s=summary["count"] * 5,
        c=summary["mean_roi"],
        cmap="RdYlGn", alpha=0.8,
        edgecolors="white", linewidths=0.8,
        vmin=df[pred_col].quantile(0.1),
        vmax=df[pred_col].quantile(0.9),
    )
    plt.colorbar(sc, ax=ax, label="Mean Predicted ROI (%)")
    ax.set_xlabel("Automation Type")
    ax.set_ylabel("Industry")
    ax.set_title("Predicted ROI Landscape — Industry × Automation Type\n(bubble size = project count)",
                 fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", rotation=60, labelsize=7.5)
    ax.tick_params(axis="y", labelsize=7.5)
    plt.tight_layout()
    return fig
