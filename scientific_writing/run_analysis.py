#!/usr/bin/env python3
"""Reproduce the BRFSS diabetes scientific-writing analysis.

Reads the balanced BRFSS 2015 diabetes indicators CSV from the repo root,
writes figures/ and analysis_results.json under scientific_writing/.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.calibration import calibration_curve
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
np.random.seed(42)
sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "diabetes_binary_5050split_health_indicators_BRFSS2015.csv"
OUT = Path(__file__).resolve().parent
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def main() -> None:
    df = pd.read_csv(DATA)
    out: dict = {
        "n": int(len(df)),
        "n_features": int(df.shape[1] - 1),
        "balance": {
            str(int(k)): int(v) for k, v in df["Diabetes_binary"].value_counts().items()
        },
    }

    cont = ["BMI", "MentHlth", "PhysHlth", "GenHlth", "Age", "Education", "Income"]
    desc = []
    for c in cont:
        a = df.loc[df.Diabetes_binary == 0, c]
        b = df.loc[df.Diabetes_binary == 1, c]
        t, p = stats.ttest_ind(a, b, equal_var=False)
        desc.append(
            {
                "variable": c,
                "no_diabetes_mean": float(a.mean()),
                "no_diabetes_sd": float(a.std()),
                "diabetes_mean": float(b.mean()),
                "diabetes_sd": float(b.std()),
                "t": float(t),
                "p": float(p),
                "cohen_d": float(
                    (b.mean() - a.mean()) / np.sqrt((a.std() ** 2 + b.std() ** 2) / 2)
                ),
            }
        )
    out["continuous"] = desc

    bin_vars = [
        "HighBP",
        "HighChol",
        "CholCheck",
        "Smoker",
        "Stroke",
        "HeartDiseaseorAttack",
        "PhysActivity",
        "Fruits",
        "Veggies",
        "HvyAlcoholConsump",
        "AnyHealthcare",
        "NoDocbcCost",
        "DiffWalk",
        "Sex",
    ]
    ors = []
    for v in bin_vars:
        tab = pd.crosstab(df[v], df["Diabetes_binary"])
        a = int(tab.loc[1, 1]) if 1 in tab.index and 1 in tab.columns else 0
        b = int(tab.loc[1, 0]) if 1 in tab.index and 0 in tab.columns else 0
        c = int(tab.loc[0, 1]) if 0 in tab.index and 1 in tab.columns else 0
        d = int(tab.loc[0, 0]) if 0 in tab.index and 0 in tab.columns else 0
        a2, b2, c2, d2 = a + 0.5, b + 0.5, c + 0.5, d + 0.5
        oddsr = (a2 * d2) / (b2 * c2)
        se = np.sqrt(1 / a2 + 1 / b2 + 1 / c2 + 1 / d2)
        ci_lo, ci_hi = np.exp(np.log(oddsr) - 1.96 * se), np.exp(np.log(oddsr) + 1.96 * se)
        chi2, p, _, _ = stats.chi2_contingency([[a, b], [c, d]])
        ors.append(
            {
                "variable": v,
                "prev_diabetes_exposed": float(a / (a + b)) if (a + b) else None,
                "prev_diabetes_unexposed": float(c / (c + d)) if (c + d) else None,
                "OR": float(oddsr),
                "CI_low": float(ci_lo),
                "CI_high": float(ci_hi),
                "chi2": float(chi2),
                "p": float(p),
                "n_exposed": int(a + b),
                "n_unexposed": int(c + d),
            }
        )
    out["odds_ratios"] = sorted(ors, key=lambda x: -x["OR"])

    corr = (
        df.corr(numeric_only=True)["Diabetes_binary"]
        .drop("Diabetes_binary")
        .sort_values(key=abs, ascending=False)
    )
    out["correlations"] = {k: float(v) for k, v in corr.items()}

    X = df.drop(columns=["Diabetes_binary"])
    y = df["Diabetes_binary"].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Logistic Regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=2000, random_state=42)),
            ]
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            max_depth=12,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.08, random_state=42
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    model_results = []
    fitted = {}
    for name, model in models.items():
        cv_auc = cross_val_score(
            model, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1
        )
        model.fit(X_train, y_train)
        fitted[name] = model
        proba = model.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        model_results.append(
            {
                "model": name,
                "cv_auc_mean": float(cv_auc.mean()),
                "cv_auc_sd": float(cv_auc.std()),
                "test_auc": float(roc_auc_score(y_test, proba)),
                "accuracy": float(accuracy_score(y_test, pred)),
                "precision": float(precision_score(y_test, pred)),
                "recall": float(recall_score(y_test, pred)),
                "f1": float(f1_score(y_test, pred)),
                "brier": float(brier_score_loss(y_test, proba)),
                "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
            }
        )
    out["models"] = model_results

    lr = fitted["Logistic Regression"]
    coef = lr.named_steps["clf"].coef_[0]
    coef_df = pd.DataFrame(
        {"feature": list(X.columns), "coef": coef, "OR": np.exp(coef)}
    ).sort_values("OR", ascending=False)
    out["logistic_coefficients"] = [
        {"feature": r.feature, "coef": float(r.coef), "OR": float(r.OR)}
        for r in coef_df.itertuples()
    ]

    rf = fitted["Random Forest"]
    imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    out["rf_importance"] = {k: float(v) for k, v in imp.items()}

    gb = fitted["Gradient Boosting"]
    gimp = pd.Series(gb.feature_importances_, index=X.columns).sort_values(ascending=False)
    out["gb_importance"] = {k: float(v) for k, v in gimp.items()}

    best_name = max(model_results, key=lambda m: m["test_auc"])["model"]
    best = fitted[best_name]
    best_proba = best.predict_proba(X_test)[:, 1]
    out["best_model"] = best_name

    top_feats = list(corr.head(12).index) + ["Diabetes_binary"]
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        df[top_feats].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, square=True
    )
    plt.title("Figure 1. Correlation Matrix of Diabetes Status and Leading Predictors")
    plt.tight_layout()
    plt.savefig(FIG / "fig1_correlation_heatmap.png", dpi=200)
    plt.close()

    or_plot = pd.DataFrame(ors).sort_values("OR")
    plt.figure(figsize=(8, 7))
    ypos = np.arange(len(or_plot))
    plt.errorbar(
        or_plot["OR"],
        ypos,
        xerr=[or_plot["OR"] - or_plot["CI_low"], or_plot["CI_high"] - or_plot["OR"]],
        fmt="o",
        color="#1f4e79",
        ecolor="#7a8fa6",
        capsize=3,
    )
    plt.yticks(ypos, or_plot["variable"])
    plt.axvline(1, color="gray", ls="--", lw=1)
    plt.xscale("log")
    plt.xlabel("Odds Ratio (log scale) with 95% CI")
    plt.title("Figure 2. Unadjusted Odds Ratios for Binary Risk Factors")
    plt.tight_layout()
    plt.savefig(FIG / "fig2_odds_ratios.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.kdeplot(
        data=df,
        x="BMI",
        hue="Diabetes_binary",
        common_norm=False,
        fill=True,
        alpha=0.35,
        palette={0: "#4c78a8", 1: "#e45756"},
    )
    plt.title("Figure 3. BMI Density by Diabetes Status")
    plt.xlabel("Body Mass Index (kg/m²)")
    plt.legend(title="Diabetes", labels=["No", "Yes"])
    plt.tight_layout()
    plt.savefig(FIG / "fig3_bmi_density.png", dpi=200)
    plt.close()

    plt.figure(figsize=(7, 6))
    for name, model in fitted.items():
        proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc = roc_auc_score(y_test, proba)
        plt.plot(fpr, tpr, lw=2, label=f"{name} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Figure 4. ROC Curves on Held-Out Test Set (20%)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(FIG / "fig4_roc_curves.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 6))
    imp.head(12).sort_values().plot(kind="barh", color="#1f4e79")
    plt.xlabel("Mean Decrease in Impurity")
    plt.title("Figure 5. Random Forest Feature Importance (Top 12)")
    plt.tight_layout()
    plt.savefig(FIG / "fig5_rf_importance.png", dpi=200)
    plt.close()

    gh = df.groupby("GenHlth")["Diabetes_binary"].mean()
    plt.figure(figsize=(7, 5))
    plt.bar(gh.index.astype(int), gh.values, color="#c44e52")
    plt.xlabel("Self-Reported General Health (1=Excellent … 5=Poor)")
    plt.ylabel("Diabetes Prevalence")
    plt.title("Figure 6. Diabetes Prevalence by Self-Rated General Health")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(FIG / "fig6_genhlth_prevalence.png", dpi=200)
    plt.close()

    age = df.groupby("Age")["Diabetes_binary"].mean()
    plt.figure(figsize=(8, 5))
    plt.plot(age.index, age.values, marker="o", color="#1f4e79")
    plt.xlabel("Age Category (BRFSS coded 1–13)")
    plt.ylabel("Diabetes Prevalence")
    plt.title("Figure 7. Diabetes Prevalence Across Age Categories")
    plt.ylim(0, 1)
    plt.tight_layout()
    plt.savefig(FIG / "fig7_age_prevalence.png", dpi=200)
    plt.close()

    prob_true, prob_pred = calibration_curve(y_test, best_proba, n_bins=10)
    plt.figure(figsize=(6, 6))
    plt.plot(prob_pred, prob_true, marker="o", label=best_name)
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Fraction of Positives")
    plt.title(f"Figure 8. Calibration Curve — {best_name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(FIG / "fig8_calibration.png", dpi=200)
    plt.close()

    with open(OUT / "analysis_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print(f"Wrote results to {OUT / 'analysis_results.json'}")
    print(f"Best model: {best_name}")
    for m in model_results:
        print(
            f"  {m['model']}: test AUC={m['test_auc']:.3f}, "
            f"accuracy={m['accuracy']:.3f}, recall={m['recall']:.3f}"
        )


if __name__ == "__main__":
    main()
