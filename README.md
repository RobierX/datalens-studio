# DataLens Studio — Dynamic Automated Data Analysis & Visualization Platform

A modular, interactive, production-grade **Streamlit** web application for automated data profiling, quality auditing, non-destructive cleaning, exploratory data analysis (EDA), interactive visualization, Scikit-learn preprocessing, 22 analytical Q&A insights, and PDF/CSV/Excel report exporting.

Works dynamically with **any CSV or Excel (`.xlsx`, `.xls`) dataset** without changing a single line of source code.

---

## Features

- **Dynamic Dataset Support**
  - Upload `.csv`, `.xlsx`, or `.xls` files (with automatic encoding fallback, delimiter sniffing, and multi-sheet Excel selection).
  - Automatic detection of numerical, numeric-as-text, categorical, boolean, datetime, multi-select (`;`-separated), free-text, and identifier columns.
  - Built-in support for loading the provided Stack Overflow Developer Survey 2026 dataset or a synthetic e-commerce retail dataset to verify dynamic portability.

- **Application Sections**
  1. **Dashboard** — Executive KPI cards, missingness & data-type overview charts, dynamic top category/numeric distribution visuals, and automated insights.
  2. **Data Quality Report** — Transparent weighted **Data Quality Score (0–100)** covering completeness, uniqueness, validity, consistency, structural integrity, and outlier cleanliness; detects duplicates (exact & near-duplicates), text formatting issues, unspecified placeholder strings, invalid values, IQR outliers, high-cardinality, and constant columns.
  3. **Data Explorer** — First/last rows, full interactive table with advanced multi-type filtering (numeric ranges, categorical multi-select, date ranges, text search), column metadata schema, separate numerical/categorical views, descriptive stats, and value distributions.
  4. **Data Cleaning** — Non-destructive cleaning workspace (never mutates original data): normalize unspecified markers, missing value imputation/dropping (`mean`, `median`, `mode`, `constant`, `drop rows`, `drop columns`), duplicate removal, dtype conversion, text standardization (strip/lower/upper/title/canonical), and IQR outlier inspection with preview before remove/cap. Full cleaning audit log included.
  5. **Exploratory Data Analysis (EDA)** — Full numerical statistics (mean, median, mode, std, variance, min, Q1, Q3, max, IQR, skewness), categorical distributions (multi-select aware), dynamic GroupBy & aggregation, correlation matrices (Pearson/Spearman/Kendall), numerical-vs-categorical comparison (Kruskal-Wallis test), and categorical-vs-categorical cross-tabs (Chi-square & Cramér's V).
  6. **Visualization Studio** — All 7 interactive Plotly chart types (Histogram, Bar Chart, Pie Chart, Box Plot, Scatter Plot, Line Chart, Correlation Heatmap) with smart chart suggestions, grouping/aggregation/filtering, custom labels/titles, PNG & interactive HTML downloads, and a session chart gallery.
  7. **Data Preprocessing** — Configurable Scikit-learn pipeline: missing value handling, `LabelEncoder`, `OneHotEncoder`, `StandardScaler`, and `MinMaxScaler`, with type-safety guards, before/after comparison, and per-column transformation explanations.
  8. **Analysis Questions & Insights (Q1–Q22)** — Dedicated Pandas-powered analytical module answering all 22 analytical questions dynamically with metrics, tables, interactive Plotly charts, natural-language explanations, assumptions, dimension filters, and manual column-mapping overrides for generic datasets.
  9. **Export & Download** — Export Cleaned CSV, Cleaned Excel (with Overview & Cleaning Log sheets), Preprocessed CSV/Excel, saved visualizations (PNG/HTML), and a complete professionally formatted **PDF Analysis Report** (ReportLab).

---

## Project Architecture

```text
projectQA/
├── app.py                        # Main Streamlit web application
├── requirements.txt              # Python dependencies
├── README.md                     # Documentation
├── assets/
│   └── logo.png                  # Brand emblem
├── modules/
│   ├── data_loader.py            # CSV/Excel loading, sheet detection, demo data
│   ├── data_inspector.py         # KPIs, metadata, descriptive stats, dynamic filtering
│   ├── data_quality.py           # Automatic Data Quality Report & scoring
│   ├── data_cleaning.py          # Non-destructive cleaning & IQR outlier tools
│   ├── eda.py                    # Statistical EDA, GroupBy, correlation, tests
│   ├── visualization.py          # Plotly charts, suggestions, PNG/HTML export
│   ├── preprocessing.py          # Scikit-learn encoding & scaling pipeline
│   ├── analytical_questions.py   # Dynamic Q1–Q22 analysis engine
│   ├── insights_generator.py     # Automated & Top-3 executive insights
│   └── report_generator.py       # ReportLab PDF report builder
├── utils/
│   ├── column_detection.py       # Automatic dtype & semantic column mapping
│   ├── data_validation.py        # Upload & DataFrame validation guards
│   └── helpers.py                # Formatting, multiselect split, Pandas helpers
└── tests/
    └── test_platform.py          # Automated verification suite
```

---

## Installation & Running

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch the Application
```bash
streamlit run app.py
```

The app opens in your default browser at `http://localhost:8501`.

### 3. Run Automated Verification Tests
```bash
python tests/test_platform.py
```

---

## Analytical Assumptions (Stack Overflow Survey)

- **Multi-select columns** (`LanguagesHaveWorkedWith`, `LanguagesWantToWorkWith`, `DatabasesHaveWorkedWith`, `CloudPlatHaveWorkedWith`, `WebFrameworkHaveWorkedWith`, `DevIDEHaveWorkedWith`, `AISelect`, `AIWorkCurrentlyUse`) are split on `;` so each respondent contributes once per selected item; percentages use valid non-null respondents as the denominator.
- **Missing & unspecified values** (`NaN`, `Unknown`, `N/A`, `Not Specified`, `Prefer not to say`) are never treated as numerical values.
- **Validity checks & compensation**: Implausible numeric values (e.g., `WorkExp` outside `[0, 70]`, `YearsCode` outside `[0, 80]`, `ConvertedCompYearly <= 0` or `> $1,000,000`, `JobSat` outside `[0, 10]`) are flagged explicitly and excluded from primary summary figures; Q12 reports both filtered valid and raw parseable metrics for transparency.
- **Original data integrity**: The original uploaded dataset is preserved unmodified in session state. Cleaning and preprocessing always operate on separate copies.
