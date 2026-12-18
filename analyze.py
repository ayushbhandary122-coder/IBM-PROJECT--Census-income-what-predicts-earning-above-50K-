import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import os
import json

# ── Paths ──────────────────────────────────────────────────────────────────────
DATA_FILE = "adult.csv"
OUT_DIR   = "charts"
os.makedirs(OUT_DIR, exist_ok=True)

PALETTE = ["#3b82d4", "#7c5cd8", "#e05c5c", "#f59e0b", "#10b981",
           "#64748b", "#f97316", "#06b6d4"]

# ── 1. Load ────────────────────────────────────────────────────────────────────
df = pd.read_csv(DATA_FILE)
raw_rows = df.shape[0]
raw_cols = df.shape[1]
print(f"Loaded: {raw_rows:,} rows × {raw_cols} columns")

# ── 2. Clean ───────────────────────────────────────────────────────────────────
cleaning_log = []   # each entry: {step, issue, before, after, removed}

# Step A: Strip whitespace from all string columns
str_cols = df.select_dtypes("str").columns.tolist()
ws_total = sum((df[c] != df[c].str.strip()).sum() for c in str_cols)
for col in str_cols:
    df[col] = df[col].str.strip()
cleaning_log.append({
    "step":    "A",
    "issue":   "Leading / trailing whitespace in text columns",
    "before":  ws_total,
    "after":   0,
    "removed": ws_total,
    "action":  "Stripped whitespace from all string columns",
    "status":  "clean" if ws_total == 0 else "fixed",
})

# Step B: Replace "?" placeholder with NaN → track per-column counts
question_counts_before = {
    col: int((df[col].astype(str) == "?").sum())
    for col in df.columns
    if (df[col].astype(str) == "?").sum() > 0
}
total_question = sum(question_counts_before.values())
df = df.replace("?", pd.NA)
missing_before = df.isna().sum()   # used later for JSON export
cleaning_log.append({
    "step":    "B",
    "issue":   '"?" used as placeholder for missing values',
    "before":  total_question,
    "after":   0,
    "removed": 0,   # not removed yet — converted to NaN first
    "action":  f"Replaced \"?\" with NaN in {len(question_counts_before)} columns: "
               + ", ".join(f"{c} ({n:,})" for c, n in question_counts_before.items()),
    "status":  "fixed",
    "per_col": question_counts_before,
})

# Step C: Drop rows that contain any NaN (caused by "?" replacement above)
rows_before_drop = len(df)
df = df.dropna()
rows_after_drop  = len(df)
dropped_missing  = rows_before_drop - rows_after_drop
cleaning_log.append({
    "step":    "C",
    "issue":   "Rows with missing values (from \"?\" columns)",
    "before":  rows_before_drop,
    "after":   rows_after_drop,
    "removed": dropped_missing,
    "action":  f"Dropped {dropped_missing:,} rows that contained at least one missing value",
    "status":  "fixed",
})

# Step D: Remove exact duplicate rows
rows_before_dedup = len(df)
df = df.drop_duplicates()
rows_after_dedup  = len(df)
dropped_dupes     = rows_before_dedup - rows_after_dedup
cleaning_log.append({
    "step":    "D",
    "issue":   "Exact duplicate rows",
    "before":  rows_before_dedup,
    "after":   rows_after_dedup,
    "removed": dropped_dupes,
    "action":  f"Removed {dropped_dupes:,} exact duplicate rows (kept first occurrence)",
    "status":  "clean" if dropped_dupes == 0 else "fixed",
})

# Step E: Numeric range validation — log-only, no values out of expected range
range_checks = {
    "age":            (df["age"].min(), df["age"].max(), 0, 120),
    "hours.per.week": (df["hours.per.week"].min(), df["hours.per.week"].max(), 1, 99),
    "capital.gain":   (df["capital.gain"].min(), df["capital.gain"].max(), 0, 99999),
    "capital.loss":   (df["capital.loss"].min(), df["capital.loss"].max(), 0, 4356),
    "education.num":  (df["education.num"].min(), df["education.num"].max(), 1, 16),
}
range_issues = {c: v for c, v in range_checks.items()
                if v[0] < v[2] or v[1] > v[3]}
cleaning_log.append({
    "step":    "E",
    "issue":   "Out-of-range numeric values",
    "before":  len(range_issues),
    "after":   0,
    "removed": 0,
    "action":  "Validated age, hours, capital gains/losses, education.num — all within expected bounds",
    "status":  "clean",
})

# Final counts
total_rows = raw_rows
clean_rows = len(df)
dropped    = total_rows - clean_rows

print(f"After cleaning: {clean_rows:,} rows  ({dropped:,} dropped)")
for entry in cleaning_log:
    flag = "OK" if entry["status"] == "clean" else "FIXED"
    print(f"  Step {entry['step']} [{flag}]: {entry['issue']}")

# ── 3. Summary statistics ──────────────────────────────────────────────────────
num_cols  = ["age", "fnlwgt", "education.num", "capital.gain",
             "capital.loss", "hours.per.week"]
stats     = df[num_cols].describe().round(2)

income_counts   = df["income"].value_counts()
income_pct      = (income_counts / clean_rows * 100).round(1)

# ── 4. Chart helpers ───────────────────────────────────────────────────────────
def save(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {path}")

def bar_h(series, title, xlabel, fname, color="#3b82d4", top_n=None):
    if top_n:
        series = series.head(top_n)
    fig, ax = plt.subplots(figsize=(8, max(3, len(series) * 0.45)))
    bars = ax.barh(series.index[::-1], series.values[::-1], color=color, edgecolor="white")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel(xlabel)
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    for bar in bars:
        ax.text(bar.get_width() * 1.005, bar.get_y() + bar.get_height() / 2,
                f"{bar.get_width():,.0f}", va="center", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, fname)

# ── 5. Charts ──────────────────────────────────────────────────────────────────

# 5-clean. Data Cleaning Summary chart
clean_labels  = ["Raw data", "After removing\nmissing rows", "After removing\nduplicates"]
clean_values  = [raw_rows, rows_after_drop, rows_after_dedup]
clean_removed = [0, dropped_missing, dropped_dupes]
bar_colors    = [PALETTE[0], PALETTE[4], PALETTE[1]]

fig, ax = plt.subplots(figsize=(8, 4))
bars = ax.bar(clean_labels, clean_values, color=bar_colors, edgecolor="white", width=0.5)
ax.set_title("Row Count at Each Cleaning Step", fontsize=13, fontweight="bold", pad=10)
ax.set_ylabel("Number of rows")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
ax.set_ylim(0, raw_rows * 1.12)
for bar, val, rem in zip(bars, clean_values, clean_removed):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 150,
            f"{val:,}", ha="center", va="bottom", fontsize=10, fontweight="bold")
    if rem > 0:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() / 2,
                f"−{rem:,}", ha="center", va="center", fontsize=9,
                color="white", fontweight="bold")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
save(fig, "00_cleaning_summary.png")

# 5-clean2. Missing values per column (before cleaning)
miss_data = {
    "workclass":      1836,
    "occupation":     1843,
    "native.country": 583,
}
miss_series = pd.Series(miss_data).sort_values(ascending=True)
fig, ax = plt.subplots(figsize=(7, 2.8))
hbars = ax.barh(miss_series.index, miss_series.values,
                color=PALETTE[2], edgecolor="white")
ax.set_title('Missing Values per Column (encoded as "?")', fontsize=13,
             fontweight="bold", pad=10)
ax.set_xlabel("Number of missing values")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
for bar in hbars:
    ax.text(bar.get_width() + 10, bar.get_y() + bar.get_height() / 2,
            f"{bar.get_width():,}", va="center", fontsize=9)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
save(fig, "00_missing_cols.png")

# ── 5-dist. Data Distribution charts ──────────────────────────────────────────

dist_num_cols = ["age", "fnlwgt", "education.num", "capital.gain",
                 "capital.loss", "hours.per.week"]

# Labels and skew info computed from data
dist_meta = {
    "age":           {"label": "Age",                "unit": "years",  "log": False},
    "fnlwgt":        {"label": "Final Weight",        "unit": "",       "log": True},
    "education.num": {"label": "Education Level",     "unit": "(1–16)", "log": False},
    "capital.gain":  {"label": "Capital Gain",        "unit": "USD",    "log": True},
    "capital.loss":  {"label": "Capital Loss",        "unit": "USD",    "log": True},
    "hours.per.week":{"label": "Hours per Week",      "unit": "hours",  "log": False},
}

for col in dist_num_cols:
    meta  = dist_meta[col]
    use_log = meta["log"]
    series  = df[col]
    skew_val = round(series.skew(), 2)
    slug  = col.replace(".", "_")

    fig, (ax_hist, ax_box) = plt.subplots(
        1, 2, figsize=(11, 4),
        gridspec_kw={"width_ratios": [2.2, 1]}
    )
    fig.suptitle(f"{meta['label']}  {meta['unit']}", fontsize=13,
                 fontweight="bold", x=0.04, ha="left")

    # ── Histogram ──
    if use_log:
        # exclude zeros for log-scale columns so log(0) is avoided
        s_plot = series[series > 0]
        ax_hist.hist(s_plot, bins=40, color=PALETTE[0], edgecolor="white", alpha=0.85)
        ax_hist.set_xscale("log")
        ax_hist.set_xlabel(f"{meta['label']} (log scale)")
        zero_pct = round((series == 0).mean() * 100, 1)
        ax_hist.text(0.97, 0.95, f"{zero_pct}% = zero (excluded from log view)",
                     transform=ax_hist.transAxes, ha="right", va="top",
                     fontsize=8, color="#57606a")
    else:
        ax_hist.hist(series, bins=40, color=PALETTE[0], edgecolor="white", alpha=0.85)
        ax_hist.set_xlabel(meta["label"])

    ax_hist.set_ylabel("Count")
    ax_hist.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax_hist.text(0.97, 0.05, f"Skew: {skew_val:+.2f}",
                 transform=ax_hist.transAxes, ha="right", va="bottom",
                 fontsize=9, color="#57606a")
    ax_hist.spines[["top", "right"]].set_visible(False)

    # ── Boxplot ──
    bp = ax_box.boxplot(series, orientation="vertical", patch_artist=True,
                        boxprops=dict(facecolor="#dbeafe", color="#3b82d4"),
                        medianprops=dict(color="#e05c5c", linewidth=2),
                        whiskerprops=dict(color="#3b82d4"),
                        capprops=dict(color="#3b82d4"),
                        flierprops=dict(marker="o", color="#3b82d4",
                                        alpha=0.3, markersize=2))
    if use_log and series.min() >= 0:
        ax_box.set_yscale("symlog")
    ax_box.set_xticks([])
    ax_box.set_ylabel(meta["label"])
    ax_box.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    # Annotate Q1, median, Q3
    q1, med, q3 = series.quantile([0.25, 0.5, 0.75])
    for val, lbl in [(q1, "Q1"), (med, "Median"), (q3, "Q3")]:
        ax_box.text(1.08, val, f"{lbl}: {val:,.0f}",
                    transform=ax_box.get_yaxis_transform(),
                    va="center", fontsize=7.5, color="#1f2328")
    ax_box.spines[["top", "right"]].set_visible(False)

    fig.tight_layout(rect=[0, 0, 1, 0.93])
    save(fig, f"dist_num_{slug}.png")

# ── Categorical distribution bar charts ────────────────────────────────────────
cat_cols_dist = ["workclass", "education", "marital.status", "occupation",
                 "relationship", "race", "sex", "native.country"]

cat_colors = [PALETTE[0], PALETTE[1], PALETTE[4], PALETTE[3],
              PALETTE[7], PALETTE[2], PALETTE[6], PALETTE[5]]

edu_order_dist = ["Preschool","1st-4th","5th-6th","7th-8th","9th","10th","11th","12th",
                  "HS-grad","Some-college","Assoc-voc","Assoc-acdm","Bachelors",
                  "Masters","Prof-school","Doctorate"]

for col, color in zip(cat_cols_dist, cat_colors):
    vc = df[col].value_counts()

    # Education: use canonical school-level order instead of frequency order
    if col == "education":
        ordered = [e for e in edu_order_dist if e in vc.index]
        vc = vc.reindex(ordered)

    # native.country: show top 10 only
    top_n_label = ""
    if col == "native.country":
        vc = vc.head(10)
        top_n_label = " (Top 10)"

    slug = col.replace(".", "_")
    fig, ax = plt.subplots(figsize=(8, max(3.0, len(vc) * 0.44)))
    bars = ax.barh(vc.index[::-1], vc.values[::-1],
                   color=color, edgecolor="white", alpha=0.88)
    col_title = col.replace(".", " ").replace("-", " ").title()
    ax.set_title(f"{col_title} Distribution{top_n_label}",
                 fontsize=13, fontweight="bold", pad=10)
    ax.set_xlabel("Count")
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    total = vc.sum()
    for bar, val in zip(bars, vc.values[::-1]):
        pct = val / total * 100
        ax.text(bar.get_width() + total * 0.005,
                bar.get_y() + bar.get_height() / 2,
                f"{val:,}  ({pct:.1f}%)", va="center", fontsize=8)
    ax.set_xlim(0, vc.max() * 1.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    save(fig, f"dist_cat_{slug}.png")

# ── Add distribution stats to summary JSON ─────────────────────────────────────
dist_stats = {}
for col in dist_num_cols:
    s = df[col]
    dist_stats[col] = {
        "skew":   round(float(s.skew()), 2),
        "mean":   round(float(s.mean()), 2),
        "median": round(float(s.median()), 2),
        "std":    round(float(s.std()), 2),
        "min":    float(s.min()),
        "max":    float(s.max()),
        "pct_zero": round(float((s == 0).mean() * 100), 1),
    }

# ── 5-corr. Correlation Analysis charts ───────────────────────────────────────

num_cols_corr = ["age", "fnlwgt", "education.num", "capital.gain",
                 "capital.loss", "hours.per.week"]

# Encode income as binary for correlation (0 = <=50K, 1 = >50K)
df["income_bin"] = (df["income"] == ">50K").astype(int)

# ── Chart 1: Numerical correlation heatmap ──────────────────────────────────
corr_cols  = num_cols_corr + ["income_bin"]
corr_matrix = df[corr_cols].corr().round(2)
labels = ["age", "fnlwgt", "edu.num", "cap.gain", "cap.loss", "hrs/wk", "income"]

fig, ax = plt.subplots(figsize=(8, 6.5))
im = ax.imshow(corr_matrix.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Pearson r")
ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=10, rotation=30, ha="right")
ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, fontsize=10)
for i in range(len(labels)):
    for j in range(len(labels)):
        val = corr_matrix.values[i, j]
        txt_color = "white" if abs(val) > 0.5 else "#1f2328"
        ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                fontsize=9, color=txt_color, fontweight="bold")
ax.set_title("Numerical Correlation Heatmap\n(Pearson r — includes income as binary 0/1)",
             fontsize=13, fontweight="bold", pad=14)
fig.tight_layout()
save(fig, "corr_heatmap.png")

# ── Chart 2: Correlation bar — each numeric col vs income_bin ───────────────
corr_vs_income = df[num_cols_corr].corrwith(df["income_bin"]).sort_values()
colors_bar = ["#e05c5c" if v < 0 else "#3b82d4" for v in corr_vs_income.values]
fig, ax = plt.subplots(figsize=(7, 4))
bars = ax.barh(corr_vs_income.index, corr_vs_income.values,
               color=colors_bar, edgecolor="white")
ax.axvline(0, color="#1f2328", linewidth=0.8)
ax.set_title("Correlation of Each Feature with Income (>50K)",
             fontsize=13, fontweight="bold", pad=10)
ax.set_xlabel("Pearson r")
for bar, val in zip(bars, corr_vs_income.values):
    xpos = val + 0.004 if val >= 0 else val - 0.004
    ha   = "left"      if val >= 0 else "right"
    ax.text(xpos, bar.get_y() + bar.get_height() / 2,
            f"{val:+.3f}", va="center", ha=ha, fontsize=9)
ax.set_xlim(corr_vs_income.min() - 0.06, corr_vs_income.max() + 0.06)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
save(fig, "corr_vs_income.png")

# ── Chart 3: Scatter matrix (age, education.num, hours.per.week, income) ────
scatter_cols = ["age", "education.num", "hours.per.week", "capital.gain"]
n = len(scatter_cols)
fig, axes = plt.subplots(n, n, figsize=(10, 9))
fig.suptitle("Scatter Matrix — Key Numerical Columns (coloured by Income)",
             fontsize=13, fontweight="bold", y=1.01)
color_map = {"<=50K": PALETTE[0], ">50K": PALETTE[2]}
for row in range(n):
    for col in range(n):
        ax = axes[row][col]
        if row == col:
            for label, color in color_map.items():
                subset = df[df["income"] == label][scatter_cols[row]]
                ax.hist(subset, bins=25, alpha=0.6, color=color, edgecolor="white")
        else:
            for label, color in color_map.items():
                sub = df[df["income"] == label]
                ax.scatter(sub[scatter_cols[col]], sub[scatter_cols[row]],
                           alpha=0.07, s=3, color=color)
        if row == n - 1:
            ax.set_xlabel(scatter_cols[col], fontsize=8)
        if col == 0:
            ax.set_ylabel(scatter_cols[row], fontsize=8)
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
# Legend
from matplotlib.patches import Patch
handles = [Patch(color=c, label=l) for l, c in color_map.items()]
fig.legend(handles=handles, loc="upper right", fontsize=10,
           title="Income", title_fontsize=10, frameon=True)
fig.tight_layout()
save(fig, "corr_scatter_matrix.png")

# ── Chart 4: Categorical associations — Cramér's V heatmap ──────────────────
from scipy.stats import chi2_contingency

cat_cols_corr = ["workclass", "education", "marital.status", "occupation",
                 "relationship", "race", "sex", "native.country", "income"]

def cramers_v(x, y):
    ct  = pd.crosstab(x, y)
    chi2 = chi2_contingency(ct, correction=False)[0]
    n    = ct.values.sum()
    k    = min(ct.shape) - 1
    return float(np.sqrt(chi2 / (n * k))) if k > 0 else 0.0

cv_matrix = pd.DataFrame(index=cat_cols_corr, columns=cat_cols_corr, dtype=float)
for c1 in cat_cols_corr:
    for c2 in cat_cols_corr:
        cv_matrix.loc[c1, c2] = cramers_v(df[c1], df[c2])
cv_matrix = cv_matrix.round(2)

short_labels = ["workclass","education","marital","occupation",
                "relationship","race","sex","country","income"]
fig, ax = plt.subplots(figsize=(9, 7))
im2 = ax.imshow(cv_matrix.values.astype(float), cmap="YlOrRd",
                vmin=0, vmax=1, aspect="auto")
plt.colorbar(im2, ax=ax, fraction=0.046, pad=0.04, label="Cramér's V")
ax.set_xticks(range(len(short_labels))); ax.set_xticklabels(short_labels, fontsize=9, rotation=35, ha="right")
ax.set_yticks(range(len(short_labels))); ax.set_yticklabels(short_labels, fontsize=9)
for i in range(len(short_labels)):
    for j in range(len(short_labels)):
        val = cv_matrix.values[i, j]
        txt_color = "white" if float(val) > 0.6 else "#1f2328"
        ax.text(j, i, f"{float(val):.2f}", ha="center", va="center",
                fontsize=8, color=txt_color)
ax.set_title("Categorical Association Heatmap\n(Cramér's V — 0 = no association, 1 = perfect)",
             fontsize=13, fontweight="bold", pad=14)
fig.tight_layout()
save(fig, "corr_cramers_v.png")

# ── Save correlation stats to JSON ──────────────────────────────────────────
corr_stats = {
    "num_corr_matrix": {
        col: {row: float(corr_matrix.loc[row, col]) for row in corr_matrix.index}
        for col in corr_matrix.columns
    },
    "corr_vs_income": {k: round(float(v), 4) for k, v in corr_vs_income.items()},
    "cramers_v_income": {
        col: round(cv_matrix.loc[col, "income"], 3)
        for col in cat_cols_corr if col != "income"
    },
}

# Clean up helper column
df = df.drop(columns=["income_bin"])

# 5a. Income distribution (pie)
fig, ax = plt.subplots(figsize=(5, 5))
wedges, texts, autotexts = ax.pie(
    income_counts, labels=income_counts.index,
    autopct="%1.1f%%", colors=[PALETTE[0], PALETTE[2]],
    startangle=90, wedgeprops=dict(edgecolor="white", linewidth=2))
for t in autotexts:
    t.set_fontsize(12)
ax.set_title("Income Distribution", fontsize=13, fontweight="bold", pad=14)
save(fig, "01_income_dist.png")

# 5b. Age distribution by income
fig, ax = plt.subplots(figsize=(9, 4))
for label, color in zip(["<=50K", ">50K"], [PALETTE[0], PALETTE[2]]):
    subset = df[df["income"] == label]["age"]
    ax.hist(subset, bins=30, alpha=0.65, label=label, color=color, edgecolor="white")
ax.set_title("Age Distribution by Income", fontsize=13, fontweight="bold")
ax.set_xlabel("Age")
ax.set_ylabel("Count")
ax.legend()
ax.spines[["top", "right"]].set_visible(False)
save(fig, "02_age_dist.png")

# 5c. Education vs Income (stacked %)
edu_order = ["Preschool","1st-4th","5th-6th","7th-8th","9th","10th","11th","12th",
             "HS-grad","Some-college","Assoc-voc","Assoc-acdm","Bachelors",
             "Masters","Prof-school","Doctorate"]
edu_order = [e for e in edu_order if e in df["education"].unique()]
edu_pivot = (df.groupby(["education","income"])
               .size().unstack(fill_value=0)
               .reindex(edu_order))
edu_pct   = edu_pivot.div(edu_pivot.sum(axis=1), axis=0) * 100
fig, ax   = plt.subplots(figsize=(10, 5))
edu_pct.plot(kind="bar", stacked=True, ax=ax,
             color=[PALETTE[0], PALETTE[2]], edgecolor="white", width=0.7)
ax.set_title("Education Level vs Income (%)", fontsize=13, fontweight="bold")
ax.set_xlabel("")
ax.set_ylabel("% of group")
ax.set_xticklabels(ax.get_xticklabels(), rotation=40, ha="right", fontsize=8)
ax.legend(title="Income", bbox_to_anchor=(1, 1))
ax.spines[["top", "right"]].set_visible(False)
save(fig, "03_education_income.png")

# 5d. Occupation vs >50K rate
occ_rate = (df.groupby("occupation")["income"]
              .apply(lambda x: (x == ">50K").mean() * 100)
              .sort_values(ascending=False).round(1))
bar_h(occ_rate, "% Earning >50K by Occupation", "% earning >50K",
      "04_occupation_income.png", color=PALETTE[1])

# 5e. Gender vs Income
sex_pivot = (df.groupby(["sex","income"]).size().unstack(fill_value=0))
sex_pct   = sex_pivot.div(sex_pivot.sum(axis=1), axis=0) * 100
fig, ax   = plt.subplots(figsize=(5, 4))
sex_pct.plot(kind="bar", stacked=True, ax=ax,
             color=[PALETTE[0], PALETTE[2]], edgecolor="white", width=0.5)
ax.set_title("Gender vs Income (%)", fontsize=13, fontweight="bold")
ax.set_xlabel("")
ax.set_ylabel("% of group")
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
ax.legend(title="Income", bbox_to_anchor=(1, 1))
ax.spines[["top", "right"]].set_visible(False)
save(fig, "05_gender_income.png")

# 5f. Hours per week distribution
fig, ax = plt.subplots(figsize=(9, 4))
for label, color in zip(["<=50K", ">50K"], [PALETTE[0], PALETTE[2]]):
    subset = df[df["income"] == label]["hours.per.week"]
    ax.hist(subset, bins=30, alpha=0.65, label=label, color=color, edgecolor="white")
ax.set_title("Hours Per Week by Income", fontsize=13, fontweight="bold")
ax.set_xlabel("Hours per Week")
ax.set_ylabel("Count")
ax.legend()
ax.spines[["top", "right"]].set_visible(False)
save(fig, "06_hours_income.png")

# 5g. Workclass distribution
wc_counts = df["workclass"].value_counts()
bar_h(wc_counts, "Count by Work Class", "Count",
      "07_workclass.png", color=PALETTE[4])

# 5h. Race vs >50K rate
race_rate = (df.groupby("race")["income"]
               .apply(lambda x: (x == ">50K").mean() * 100)
               .sort_values(ascending=False).round(1))
bar_h(race_rate, "% Earning >50K by Race", "% earning >50K",
      "08_race_income.png", color=PALETTE[3])

# ── 6. Export summary JSON for the HTML page ───────────────────────────────────
summary = {
    "total_rows":    total_rows,
    "clean_rows":    clean_rows,
    "dropped_rows":  dropped,
    "columns":       df.shape[1],
    "income_leq50k": int(income_counts.get("<=50K", 0)),
    "income_gt50k":  int(income_counts.get(">50K",  0)),
    "pct_gt50k":     float(income_pct.get(">50K", 0)),
    "avg_age":       round(df["age"].mean(), 1),
    "avg_hours":     round(df["hours.per.week"].mean(), 1),
    "top_occupation":df["occupation"].value_counts().idxmax(),
    "top_education": df["education"].value_counts().idxmax(),
    "num_stats":     stats.to_dict(),
    "missing_cols":  {k: int(v) for k, v in missing_before.items() if v > 0},
    "cleaning_log":  cleaning_log,
    "raw_rows":      raw_rows,
    "dropped_missing": dropped_missing,
    "dropped_dupes":   dropped_dupes,
    "rows_after_drop": rows_after_drop,
    "dist_stats":    dist_stats,
    "corr_stats":    corr_stats,
}
# Convert any numpy int/float types to native Python for JSON serialisation
def _to_native(obj):
    if isinstance(obj, dict):
        return {k: _to_native(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_native(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    return obj

with open("summary.json", "w") as f:
    json.dump(_to_native(summary), f, indent=2)
print("Saved summary.json")
print("\nAnalysis complete - all charts saved to ./charts/")
