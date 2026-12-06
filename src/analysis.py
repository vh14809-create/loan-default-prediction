"""Real-world Finance project: end-to-end loan default analysis and prediction."""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (roc_auc_score, roc_curve, confusion_matrix, precision_score, recall_score,
                             f1_score, accuracy_score, ConfusionMatrixDisplay, precision_recall_curve)

sns.set_theme(style="whitegrid"); OUT, SEED = "outputs/", 42
R = []
def save(n): plt.tight_layout(); plt.savefig(OUT + n, dpi=140); plt.close()

# ---------- 1. LOAD & CLEAN ----------
df = pd.read_csv("data/loan_data.csv")
R.append(f"Raw: {df.shape} | duplicates (ignoring id): {df.drop(columns='loan_id').duplicated().sum()} | missing cells: {int(df.isna().sum().sum())}")
df = df.drop_duplicates(subset=df.columns.drop("loan_id")).reset_index(drop=True)
R.append(f"After de-duplication: {df.shape} | default rate: {df.default.mean():.1%}")
R.append("Missing by column:\n" + df.isna().sum()[df.isna().sum() > 0].to_string())

# ---------- 2. EDA ----------
num = ["age", "annual_income", "employment_years", "credit_score", "loan_amount", "term_months",
       "interest_rate", "dti", "credit_utilization", "past_delinquencies"]
cat = ["home_ownership", "loan_purpose"]

fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
df.default.map({0: "Repaid", 1: "Defaulted"}).value_counts().plot.bar(ax=ax[0], color=["#21918c", "#c0392b"], rot=0)
ax[0].set_title("Loan Outcome (class imbalance)")
sns.heatmap(df[num + ["default"]].corr()[["default"]].drop("default").sort_values("default"), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax[1], cbar=False)
ax[1].set_title("Correlation with Default"); save("01_target_and_correlation.png")
corr_t = df[num + ["default"]].corr()["default"].drop("default").sort_values()
R.append("Correlation with default (strongest):\n" + corr_t.reindex(corr_t.abs().sort_values(ascending=False).index).head(5).round(3).to_string())

fig, axes = plt.subplots(2, 3, figsize=(15, 8))
for ax, c in zip(axes.ravel(), ["credit_score", "dti", "credit_utilization", "interest_rate", "annual_income", "past_delinquencies"]):
    sns.kdeplot(data=df, x=c, hue=df.default.map({0: "Repaid", 1: "Defaulted"}), fill=True, common_norm=False, ax=ax, palette=["#21918c", "#c0392b"])
    ax.set_title(f"{c} by outcome")
save("02_risk_factor_distributions.png")

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, c in zip(axes, ["loan_purpose", "home_ownership", "term_months"]):
    (df.groupby(c).default.mean() * 100).sort_values().plot.barh(ax=ax, color="#3b528b"); ax.set_title(f"Default rate (%) by {c}"); ax.set_ylabel("")
save("03_default_rate_by_segment.png")
for c in cat + ["term_months"]:
    R.append(f"Default rate by {c}:\n" + (df.groupby(c).default.mean() * 100).round(1).sort_values(ascending=False).to_string())

# ---------- 3. MODELING ----------
X, y = df.drop(columns=["loan_id", "default"]), df.default
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
pre = ColumnTransformer([("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
                         ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced", random_state=SEED),
    "Gradient Boosting": GradientBoostingClassifier(random_state=SEED),
}
fit, proba, rows = {}, {}, []
for name, m in models.items():
    p = Pipeline([("pre", pre), ("model", m)]).fit(X_tr, y_tr)
    pr = p.predict_proba(X_te)[:, 1]
    # choose threshold maximising F1 on training CV-free simple rule: use 0.5 for balanced models, tuned for GB
    thr = 0.5 if name != "Gradient Boosting" else float(y_tr.mean())
    pred = (pr >= thr).astype(int)
    fit[name], proba[name] = p, pr
    rows.append({"Model": name, "CV ROC-AUC": cross_val_score(Pipeline([("pre", pre), ("model", m)]), X_tr, y_tr, cv=5, scoring="roc_auc").mean(),
                 "Test ROC-AUC": roc_auc_score(y_te, pr), "Accuracy": accuracy_score(y_te, pred),
                 "Precision": precision_score(y_te, pred), "Recall": recall_score(y_te, pred), "F1": f1_score(y_te, pred), "Threshold": thr})
res = pd.DataFrame(rows).set_index("Model").round(3); res.to_csv(OUT + "model_results.csv")
R.append("MODEL COMPARISON\n" + res.to_string())
best = res["Test ROC-AUC"].idxmax(); R.append(f"Best model by ROC-AUC: {best}")

plt.figure(figsize=(7, 6))
for n_, pr in proba.items():
    f, t, _ = roc_curve(y_te, pr); plt.plot(f, t, lw=2, label=f"{n_} (AUC {roc_auc_score(y_te, pr):.3f})")
plt.plot([0, 1], [0, 1], "k--"); plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate"); plt.title("ROC Curves"); plt.legend(loc="lower right"); save("04_roc_curves.png")

thr_b = res.loc[best, "Threshold"]
cm = confusion_matrix(y_te, (proba[best] >= thr_b).astype(int))
ConfusionMatrixDisplay(cm, display_labels=["Repaid", "Defaulted"]).plot(cmap="Blues", colorbar=False); plt.title(f"Confusion Matrix - {best}"); save("05_confusion_matrix.png")

pi = permutation_importance(fit[best], X_te, y_te, scoring="roc_auc", n_repeats=10, random_state=SEED)
imp = pd.Series(pi.importances_mean, index=X.columns).sort_values()
plt.figure(figsize=(8, 5.5)); imp.plot.barh(color="#3b528b"); plt.title(f"Key Drivers of Default (permutation importance, {best})"); plt.xlabel("Drop in ROC-AUC when shuffled"); save("06_feature_importance.png")
R.append("Top drivers of default:\n" + imp.sort_values(ascending=False).head(5).round(4).to_string())

# ---------- 4. BUSINESS VIEW: RISK TIERS ----------
te = X_te.copy(); te["risk_score"] = proba[best]; te["default"] = y_te.values
te["tier"] = pd.qcut(te.risk_score, 5, labels=["Very Low", "Low", "Medium", "High", "Very High"])
tier = te.groupby("tier", observed=True).default.agg(["count", "mean"]).rename(columns={"mean": "actual_default_rate"})
tier["actual_default_rate"] = (tier.actual_default_rate * 100).round(1)
tier.to_csv(OUT + "risk_tiers.csv"); R.append("Risk tiers (test set):\n" + tier.to_string())
plt.figure(figsize=(7, 4.5)); sns.barplot(x=tier.index, y=tier.actual_default_rate, color="#c0392b")
plt.ylabel("Actual default rate (%)"); plt.xlabel("Predicted risk tier"); plt.title("Model Separates Safe from Risky Borrowers"); save("07_risk_tiers.png")

open(OUT + "analysis_report.txt", "w").write("\n\n".join(R)); print("\n\n".join(R))
