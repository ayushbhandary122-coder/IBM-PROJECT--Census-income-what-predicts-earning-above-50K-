# Census Income Analysis
### What predicts earning above $50K?

> **Student Project** · Ayush C Bhandary · Roll 26250122 · MCA 1st Year · St. Aloysius Deemed to be University, Mangalore (AIMIT) · 19/12/2026

---

## Overview

This project performs a full exploratory data analysis (EDA) on the **UCI Adult Census Income** dataset to identify the demographic and socioeconomic features that best predict whether an individual earns more than **$50,000 per year**.

The analysis covers data cleaning, distribution profiling, correlation analysis (Pearson r & Cramér's V), descriptive statistics, and 20+ visualisations — all compiled into a single self-contained interactive HTML report with a built-in **AI Assist** chat powered by the Groq API.

---

## Project Structure

```
MY PROJECT/
│
├── adult.csv            # Raw UCI Adult Census Income dataset
├── analyze.py           # Python analysis script (generates charts + summary.json)
├── summary.json         # Auto-generated statistics exported by analyze.py
├── report.html          # Self-contained interactive HTML report
│
└── charts/              # All generated chart images (auto-created by analyze.py)
    ├── 00_cleaning_summary.png
    ├── 00_missing_cols.png
    ├── 01_income_dist.png
    ├── 02_age_dist.png
    ├── 03_education_income.png
    ├── 04_occupation_income.png
    ├── 05_gender_income.png
    ├── 06_hours_income.png
    ├── 07_workclass.png
    ├── 08_race_income.png
    ├── corr_heatmap.png
    ├── corr_vs_income.png
    ├── corr_scatter_matrix.png
    ├── corr_cramers_v.png
    ├── dist_num_*.png       # 6 numerical distribution charts
    └── dist_cat_*.png       # 8 categorical distribution charts
```

---

## Dataset

| Property | Value |
|---|---|
| **Source** | UCI Machine Learning Repository |
| **Link** | https://archive.ics.uci.edu/ml/datasets/adult |
| **Original author** | Barry Becker (extracted from 1994 US Census Bureau data) |
| **Raw records** | 32,561 |
| **Clean records** | 30,162 (after removing missing values & duplicates) |
| **Features** | 15 columns — 6 numerical, 8 categorical, 1 target |
| **Target variable** | `income` — binary: `<=50K` (75.1%) or `>50K` (24.9%) |

### Columns

| Column | Type | Description |
|---|---|---|
| `age` | Numerical | Age of the individual |
| `fnlwgt` | Numerical | Final weight (Census sampling weight) |
| `education.num` | Numerical | Education level on a 1–16 scale |
| `capital.gain` | Numerical | Investment capital gains |
| `capital.loss` | Numerical | Investment capital losses |
| `hours.per.week` | Numerical | Average hours worked per week |
| `workclass` | Categorical | Employment type (Private, Self-emp, Gov, etc.) |
| `education` | Categorical | Highest education level attained |
| `marital.status` | Categorical | Marital status |
| `occupation` | Categorical | Job occupation category |
| `relationship` | Categorical | Relationship role in household |
| `race` | Categorical | Race |
| `sex` | Categorical | Sex |
| `native.country` | Categorical | Country of origin |
| `income` | **Target** | Binary income label: `<=50K` or `>50K` |

---

## Setup & Usage

### Prerequisites

- Python 3.8+
- pip

### Install dependencies

```bash
pip install pandas matplotlib numpy scipy
```

### Run the analysis

```bash
python analyze.py
```

This will:
1. Load and clean `adult.csv`
2. Generate all chart images into the `charts/` folder
3. Export `summary.json` with all computed statistics

### View the report

Simply open `report.html` in any modern web browser — no server required.

```bash
# Windows
start report.html

# macOS
open report.html

# Linux
xdg-open report.html
```

---

## Analysis Pipeline

```
adult.csv
    │
    ▼
1. Data Loading          — pandas read_csv
    │
    ▼
2. Data Cleaning         — 5 steps
   A. Strip whitespace from string columns
   B. Replace "?" placeholder → NaN
   C. Drop rows with missing values  (-2,399 rows)
   D. Remove exact duplicates        (-23 rows)
   E. Validate numeric ranges        (all OK)
    │
    ▼
3. Descriptive Statistics — mean, std, quartiles for all numeric columns
    │
    ▼
4. Distribution Analysis  — histograms + boxplots (numerical)
                           — bar charts (categorical)
    │
    ▼
5. Correlation Analysis   — Pearson r heatmap (numerical)
                           — Feature vs income correlation bar chart
                           — Scatter matrix (key columns)
                           — Cramér's V heatmap (categorical)
    │
    ▼
6. Export                 — 20+ PNG charts → charts/
                           — summary.json
                           — report.html (pre-built, references charts/)
```

---

## Key Findings

| Finding | Detail |
|---|---|
| **Class imbalance** | Only 24.9% earn >$50K — dataset is imbalanced 3:1 |
| **Strongest predictor** | Marital status (Cramér's V = 0.45) — married individuals earn >$50K at much higher rates |
| **Education matters most** | Doctorate & Prof-school holders have the highest >$50K rates |
| **Age is positive** | Higher earners peak around age 40–50 |
| **Gender gap visible** | Males earn >$50K at ~2× the rate of females in this 1990s dataset |
| **Work hours correlate** | >$50K earners work more hours; median is 40h but spread is wider |
| **Top occupation** | Exec-managerial and Prof-specialty roles dominate the >$50K bracket |
| **Missing data** | 3 columns had missing values encoded as "?": occupation (1,843), workclass (1,836), native.country (583) |

---

## Report Features

The `report.html` file is a fully self-contained interactive report with:

- **Left navigation panel** — sticky contents menu linking to all 12 sections
- **Right panel** — student details & project metadata card
- **KPI section** — 8 headline metric cards + data quality summary bar
- **Data preview table** — scrollable sample of the dataset
- **Column descriptions** — type-coded legend and per-column cards
- **Data Cleaning section** — step-by-step audit with before/after counts
- **Distribution section** — histograms, boxplots, and categorical bar charts
- **Correlation section** — Pearson heatmap, Cramér's V heatmap, scatter matrix
- **Descriptive Statistics table** — mean, std, quartiles for all numeric columns
- **Key Insights** — 8 bullet-point findings
- **AI Assist** — live chat UI powered by Groq (reader supplies their own API key)

### AI Assist

The report includes a chat interface at the bottom that lets any reader ask questions about the dataset and analysis. It uses the [Groq API](https://console.groq.com) (free tier available) with the `llama3-8b-8192` model pre-loaded with dataset context.

> The API key is entered directly in the browser and is **never stored** — it goes straight from the browser to `api.groq.com`.

---

## Technologies Used

| Tool | Purpose |
|---|---|
| Python 3 | Data analysis & chart generation |
| pandas | Data loading, cleaning, grouping |
| matplotlib | All chart visualisations |
| numpy | Numerical computations |
| scipy | Cramér's V chi-square calculation |
| HTML / CSS / JS | Interactive report |
| Groq API (llama3) | AI Assist chat feature |

---

## License

This project is submitted as an academic assignment. The dataset is sourced from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/ml/datasets/adult) and is publicly available for research and educational use.

---

<p align="center">Made with ❤️ by Ayush C Bhandary</p>
