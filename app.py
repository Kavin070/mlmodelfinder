import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
import time
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    mean_squared_error, mean_absolute_error, r2_score,
)
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
    AdaBoostClassifier, AdaBoostRegressor,
)
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.naive_bayes import GaussianNB

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ML Model Comparator",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Mono&family=Syne:wght@600;800&display=swap');

html, body, [class*="css"] { font-family: 'Syne', sans-serif; }

/* Dark hero banner */
.hero {
    background: linear-gradient(135deg, #0f0f1a 0%, #1a0a2e 50%, #0a1a2e 100%);
    border: 1px solid #1e1e2e;
    border-radius: 16px;
    padding: 32px 36px;
    margin-bottom: 24px;
}
.hero h1 { font-size: 2.2rem; font-weight: 800; color: #e2e8f0; margin: 0 0 8px 0; }
.hero h1 span { color: #7c3aed; }
.hero p  { color: #64748b; font-size: 1rem; margin: 0; }

/* Stat cards */
.stat-row { display: flex; gap: 12px; flex-wrap: wrap; margin-bottom: 24px; }
.stat-card {
    flex: 1; min-width: 130px;
    background: #0f0f1a;
    border: 1px solid #1e1e2e;
    border-radius: 12px;
    padding: 16px 18px;
    position: relative;
    overflow: hidden;
}
.stat-card::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0; height: 3px;
    background: var(--c);
}
.stat-card .label { font-size: 0.68rem; font-weight: 700; text-transform: uppercase;
                     letter-spacing: .08em; color: #64748b; margin-bottom: 6px; }
.stat-card .value { font-size: 1.15rem; font-weight: 800; color: #e2e8f0;
                     font-family: 'Space Mono', monospace; }

/* Best model banner */
.best-banner {
    background: linear-gradient(135deg, rgba(124,58,237,.15), rgba(6,182,212,.05));
    border: 1px solid rgba(124,58,237,.35);
    border-radius: 12px; padding: 18px 22px; margin-bottom: 20px;
}
.best-banner .tag { font-size: .7rem; font-weight: 700; text-transform: uppercase;
                    letter-spacing: .1em; color: #7c3aed; margin-bottom: 6px; }
.best-banner .name { font-size: 1.4rem; font-weight: 800; color: #e2e8f0; }
.best-banner .score { font-family: 'Space Mono', monospace; color: #a78bfa;
                      font-size: 1rem; margin-top: 4px; }

/* Section headers */
.section-head {
    font-size: .72rem; font-weight: 700; text-transform: uppercase;
    letter-spacing: .1em; color: #64748b;
    border-left: 3px solid #7c3aed; padding-left: 10px;
    margin: 28px 0 14px 0;
}

/* Metric table */
.metric-table { width: 100%; border-collapse: collapse; font-size: .84rem; }
.metric-table th {
    padding: 9px 14px; text-align: left; color: #64748b;
    font-size: .7rem; text-transform: uppercase; letter-spacing: .06em;
    border-bottom: 2px solid #1e1e2e; font-family: 'Space Mono', monospace;
}
.metric-table td { padding: 11px 14px; border-bottom: 1px solid #1e1e2e;
                   font-family: 'Space Mono', monospace; color: #94a3b8; }
.metric-table tr.best td { background: rgba(124,58,237,.08);
                            border-left: 3px solid #7c3aed; color: #e2e8f0; }
.metric-table tr:hover td { background: #0f0f1a; }
.medal { font-size: 1.1rem; }

/* Hide Streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding-top: 1.5rem; }
</style>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Helper: Altair theme
# ═══════════════════════════════════════════════════════════════════════════════
PALETTE = ["#7c3aed","#06b6d4","#f59e0b","#10b981","#ef4444",
           "#8b5cf6","#0ea5e9","#f97316","#14b8a6"]

def _base_theme():
    return {
        "config": {
            "background": "transparent",
            "view": {"stroke": "transparent"},
            "font": "Syne, sans-serif",
            "axis": {
                "labelColor": "#94a3b8", "titleColor": "#64748b",
                "gridColor": "#1e1e2e", "domainColor": "#1e1e2e",
                "tickColor": "#1e1e2e", "labelFontSize": 11,
            },
            "legend": {"labelColor": "#94a3b8", "titleColor": "#64748b",
                       "labelFontSize": 11},
            "title": {"color": "#e2e8f0"},
        }
    }

alt.themes.register("dark", _base_theme)
alt.themes.enable("dark")


# ═══════════════════════════════════════════════════════════════════════════════
# ML Pipeline helpers
# ═══════════════════════════════════════════════════════════════════════════════
def preprocess(df, target):
    X = df.drop(columns=[target]).copy()
    y = df[target].copy()

    if y.dtype == "object" or str(y.dtype) == "category":
        le = LabelEncoder()
        y = pd.Series(le.fit_transform(y.astype(str)), name=target)

    for col in X.select_dtypes(include=["object", "category"]).columns:
        X[col] = LabelEncoder().fit_transform(X[col].astype(str))

    X = X.apply(pd.to_numeric, errors="coerce")
    return X, y


def build_pipe(model):
    return Pipeline([
        ("imp", SimpleImputer(strategy="mean")),
        ("scl", StandardScaler()),
        ("mdl", model),
    ])


CLASSIFIERS = {
    "Logistic Regression":   LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree":         DecisionTreeClassifier(random_state=42),
    "Random Forest":         RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting":     GradientBoostingClassifier(n_estimators=100, random_state=42),
    "AdaBoost":              AdaBoostClassifier(n_estimators=100, random_state=42),
    "SVM":                   SVC(probability=True, random_state=42),
    "KNN":                   KNeighborsClassifier(n_neighbors=5),
    "Naive Bayes":           GaussianNB(),
}

REGRESSORS = {
    "Linear Regression":  LinearRegression(),
    "Ridge Regression":   Ridge(alpha=1.0),
    "Lasso Regression":   Lasso(alpha=1.0, max_iter=10000),
    "Decision Tree":      DecisionTreeRegressor(random_state=42),
    "Random Forest":      RandomForestRegressor(n_estimators=100, random_state=42),
    "Gradient Boosting":  GradientBoostingRegressor(n_estimators=100, random_state=42),
    "AdaBoost":           AdaBoostRegressor(n_estimators=100, random_state=42),
    "SVR":                SVR(),
    "KNN":                KNeighborsRegressor(n_neighbors=5),
}


def run_models(X, y, task):
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)
    models = CLASSIFIERS if task == "classification" else REGRESSORS
    rows = []

    prog = st.progress(0, text="Training models…")
    n = len(models)

    for i, (name, mdl) in enumerate(models.items()):
        prog.progress((i) / n, text=f"Training **{name}**…")
        try:
            pipe = build_pipe(mdl)
            t0 = time.time()
            pipe.fit(X_tr, y_tr)
            train_time = round(time.time() - t0, 4)
            y_pred = pipe.predict(X_te)

            if task == "classification":
                avg = "binary" if len(np.unique(y)) == 2 else "weighted"
                cv = cross_val_score(pipe, X, y, cv=5, scoring="accuracy")
                rows.append({
                    "Algorithm": name,
                    "Accuracy":  round(accuracy_score(y_te, y_pred), 4),
                    "Precision": round(precision_score(y_te, y_pred, average=avg, zero_division=0), 4),
                    "Recall":    round(recall_score(y_te, y_pred, average=avg, zero_division=0), 4),
                    "F1 Score":  round(f1_score(y_te, y_pred, average=avg, zero_division=0), 4),
                    "CV Mean":   round(cv.mean(), 4),
                    "CV Std":    round(cv.std(), 4),
                    "Train Time (s)": train_time,
                })
            else:
                cv = cross_val_score(pipe, X, y, cv=5, scoring="r2")
                rows.append({
                    "Algorithm":  name,
                    "R² Score":   round(r2_score(y_te, y_pred), 4),
                    "RMSE":       round(np.sqrt(mean_squared_error(y_te, y_pred)), 4),
                    "MAE":        round(mean_absolute_error(y_te, y_pred), 4),
                    "CV Mean":    round(cv.mean(), 4),
                    "CV Std":     round(cv.std(), 4),
                    "Train Time (s)": train_time,
                })
        except Exception as e:
            rows.append({"Algorithm": name, "Error": str(e)})

    prog.progress(1.0, text="✅ All models trained!")
    time.sleep(0.4)
    prog.empty()
    return pd.DataFrame(rows)


# ═══════════════════════════════════════════════════════════════════════════════
# Altair chart builders
# ═══════════════════════════════════════════════════════════════════════════════
def chart_bar(df, metric, label):
    """Horizontal bar chart sorted by metric."""
    df2 = df.dropna(subset=[metric]).sort_values(metric, ascending=False).copy()
    best = df2.iloc[0]["Algorithm"]

    base = alt.Chart(df2).encode(
        y=alt.Y("Algorithm:N", sort="-x",
                axis=alt.Axis(labelLimit=200)),
        x=alt.X(f"{metric}:Q",
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format=".2f"),
                title=label),
        color=alt.condition(
            alt.datum.Algorithm == best,
            alt.value("#7c3aed"),
            alt.value("#1e3a5f"),
        ),
        tooltip=["Algorithm:N", alt.Tooltip(f"{metric}:Q", format=".4f")],
    )

    bars  = base.mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5)
    texts = base.mark_text(align="left", dx=5, fontSize=11, color="#94a3b8").encode(
        text=alt.Text(f"{metric}:Q", format=".3f")
    )
    return (bars + texts).properties(height=max(280, len(df2) * 38))


def chart_scatter(df, metric, label):
    """Bubble scatter: metric vs training time."""
    df2 = df.dropna(subset=[metric, "Train Time (s)"]).copy()
    return alt.Chart(df2).mark_point(filled=True, opacity=0.85).encode(
        x=alt.X("Train Time (s):Q", title="Training Time (seconds)"),
        y=alt.Y(f"{metric}:Q", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format=".2f"), title=label),
        size=alt.Size(f"{metric}:Q", scale=alt.Scale(range=[80, 500]), legend=None),
        color=alt.Color("Algorithm:N",
                        scale=alt.Scale(range=PALETTE),
                        legend=alt.Legend(orient="right")),
        tooltip=["Algorithm:N",
                 alt.Tooltip(f"{metric}:Q", format=".4f"),
                 alt.Tooltip("Train Time (s):Q", format=".4f")],
    ).properties(height=380)


def chart_heatmap(df, metrics):
    """Heatmap of all metrics for classification."""
    rows = []
    for _, r in df.dropna(subset=metrics[:1]).iterrows():
        for m in metrics:
            rows.append({"Algorithm": r["Algorithm"], "Metric": m, "Score": r.get(m, 0)})
    hdf = pd.DataFrame(rows)

    rects = alt.Chart(hdf).mark_rect().encode(
        x=alt.X("Metric:N", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Algorithm:N", sort=None),
        color=alt.Color("Score:Q",
                        scale=alt.Scale(domain=[0, 1],
                                        range=["#09090f","#2d1a6e","#7c3aed","#a78bfa","#ddd6fe"]),
                        legend=alt.Legend(gradientLength=120)),
        tooltip=["Algorithm:N", "Metric:N", alt.Tooltip("Score:Q", format=".4f")],
    )
    texts = alt.Chart(hdf).mark_text(fontSize=10).encode(
        x="Metric:N",
        y=alt.Y("Algorithm:N", sort=None),
        text=alt.Text("Score:Q", format=".3f"),
        color=alt.condition(
            alt.datum.Score > 0.6, alt.value("#09090f"), alt.value("#94a3b8")
        ),
    )
    return (rects + texts).properties(height=max(240, len(df) * 36))


def chart_cv(df):
    """CV mean ± std error bar chart."""
    df2 = df.dropna(subset=["CV Mean"]).copy()
    df2["Upper"] = (df2["CV Mean"] + df2["CV Std"]).clip(0, 1)
    df2["Lower"] = (df2["CV Mean"] - df2["CV Std"]).clip(0, 1)

    bars = alt.Chart(df2).mark_errorbar(ticks=True, color="#334155").encode(
        x=alt.X("Algorithm:N", sort="-y",
                axis=alt.Axis(labelAngle=-30, labelLimit=200)),
        y=alt.Y("Lower:Q", title="CV Score", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format=".2f")),
        y2=alt.Y2("Upper:Q"),
    )
    points = alt.Chart(df2).mark_point(filled=True, size=80, color="#7c3aed").encode(
        x=alt.X("Algorithm:N", sort="-y"),
        y=alt.Y("CV Mean:Q"),
        tooltip=["Algorithm:N",
                 alt.Tooltip("CV Mean:Q", format=".4f"),
                 alt.Tooltip("CV Std:Q", format=".4f")],
    )
    return (bars + points).properties(height=340)


def chart_radar_line(df, metrics, task):
    """Multi-metric parallel line chart (radar alternative)."""
    top5 = df.dropna(subset=[metrics[0]]).sort_values(metrics[0], ascending=False).head(5)
    rows = []
    for _, r in top5.iterrows():
        for m in metrics:
            rows.append({"Algorithm": r["Algorithm"], "Metric": m,
                         "Score": max(0.0, min(1.0, float(r.get(m, 0) or 0)))})
    rdf = pd.DataFrame(rows)

    return alt.Chart(rdf).mark_line(point=True).encode(
        x=alt.X("Metric:N", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format=".2f"), title="Score"),
        color=alt.Color("Algorithm:N",
                        scale=alt.Scale(range=PALETTE[:5]),
                        legend=alt.Legend(orient="bottom", columns=3)),
        detail="Algorithm:N",
        tooltip=["Algorithm:N", "Metric:N", alt.Tooltip("Score:Q", format=".4f")],
    ).properties(height=360)


def chart_training_time(df):
    """Horizontal bar for training time."""
    df2 = df.dropna(subset=["Train Time (s)"]).sort_values("Train Time (s)")
    return alt.Chart(df2).mark_bar(cornerRadiusTopRight=5, cornerRadiusBottomRight=5).encode(
        y=alt.Y("Algorithm:N", sort="x", axis=alt.Axis(labelLimit=200)),
        x=alt.X("Train Time (s):Q", title="Training Time (s)"),
        color=alt.Color("Train Time (s):Q",
                        scale=alt.Scale(range=["#10b981","#f59e0b","#ef4444"]),
                        legend=None),
        tooltip=["Algorithm:N", alt.Tooltip("Train Time (s):Q", format=".4f")],
    ).properties(height=max(240, len(df2) * 38))


# ═══════════════════════════════════════════════════════════════════════════════
# Metrics table renderer
# ═══════════════════════════════════════════════════════════════════════════════
def render_table(df, primary, task):
    medals = {0: "🥇", 1: "🥈", 2: "🥉"}
    valid = df.dropna(subset=[primary]).sort_values(primary, ascending=False).reset_index(drop=True)
    best_algo = valid.iloc[0]["Algorithm"] if len(valid) else None

    if task == "classification":
        cols = ["Algorithm","Accuracy","Precision","Recall","F1 Score","CV Mean","CV Std","Train Time (s)"]
        fmt  = {c: ".4f" for c in cols[1:]}
    else:
        cols = ["Algorithm","R² Score","RMSE","MAE","CV Mean","CV Std","Train Time (s)"]
        fmt  = {c: ".4f" for c in cols[1:]}

    rows_html = ""
    for i, row in valid.iterrows():
        medal = medals.get(i, str(i + 1))
        is_best = row["Algorithm"] == best_algo
        cls = "best" if is_best else ""
        cells = f"<td><span class='medal'>{medal}</span></td>"
        for c in cols:
            val = row.get(c, "—")
            if c in fmt and pd.notna(val):
                try: val = f"{float(val):{fmt[c]}}"
                except: pass
            cells += f"<td>{val}</td>"
        rows_html += f"<tr class='{cls}'>{cells}</tr>"

    header = "<th>#</th>" + "".join(f"<th>{c}</th>" for c in cols)
    html = f"""
    <table class='metric-table'>
        <thead><tr>{header}</tr></thead>
        <tbody>{rows_html}</tbody>
    </table>"""
    st.markdown(html, unsafe_allow_html=True)

    # Failed models
    failed = df[df["Algorithm"].isin(df[df.get("Error", pd.Series(dtype=str)).notna()]["Algorithm"].tolist() if "Error" in df.columns else [])]
    if len(failed):
        st.error("**Failed models:** " + ", ".join(failed["Algorithm"].tolist()))


# ═══════════════════════════════════════════════════════════════════════════════
# Sidebar
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("### ⚙️ Configuration")

    problem = st.text_area(
        "Problem Statement",
        placeholder="e.g. Predict if a bank customer will default on a loan based on financial history…",
        height=110,
    )

    uploaded = st.file_uploader(
        "Upload Dataset",
        type=["csv", "xlsx", "xls", "json"],
        help="CSV, Excel, or JSON. Target column = last column by default.",
    )

    task_opt = st.selectbox("Task Type", ["Auto-detect", "Classification", "Regression"])
    target_col_input = st.text_input("Target Column", placeholder="Leave blank → last column")

    run_btn = st.button("▶  Run Comparison", use_container_width=True, type="primary")

    st.divider()
    st.markdown("""
    **Supported algorithms**
    - 8 Classifiers (LR, DT, RF, GB, Ada, SVM, KNN, NB)
    - 9 Regressors (Lin, Ridge, Lasso, DT, RF, GB, Ada, SVR, KNN)
    
    **Charts (Altair)**
    - 📊 Accuracy / R² bar chart
    - 🗺️ Metric heatmap
    - 🎯 Scatter: score vs train time
    - 🕸️ Multi-metric radar line
    - 📈 CV scores with error bars
    - ⏱️ Training time comparison
    """)


# ═══════════════════════════════════════════════════════════════════════════════
# Hero Banner
# ═══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class='hero'>
  <h1>ML Model <span>Comparator</span></h1>
  <p>Upload any dataset · describe your problem · compare every algorithm visually with Altair</p>
</div>
""", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Main Logic
# ═══════════════════════════════════════════════════════════════════════════════
if run_btn:
    if not uploaded:
        st.error("⚠️ Please upload a dataset.")
        st.stop()
    if not problem.strip():
        st.error("⚠️ Please describe your problem statement.")
        st.stop()

    # ── Load dataset ──────────────────────────────────────────────────────────
    try:
        name = uploaded.name.lower()
        if name.endswith(".csv"):
            df = pd.read_csv(uploaded)
        elif name.endswith((".xlsx", ".xls")):
            df = pd.read_excel(uploaded)
        elif name.endswith(".json"):
            df = pd.read_json(uploaded)
        else:
            st.error("Unsupported file format."); st.stop()
    except Exception as e:
        st.error(f"Could not read file: {e}"); st.stop()

    df = df.dropna(axis=1, how="all")

    # ── Target column ─────────────────────────────────────────────────────────
    target = target_col_input.strip() if target_col_input.strip() else df.columns[-1]
    if target not in df.columns:
        st.error(f"Column '{target}' not found. Columns: {list(df.columns)}"); st.stop()

    # ── Task type ─────────────────────────────────────────────────────────────
    if task_opt == "Auto-detect":
        nuniq = df[target].nunique()
        task = "classification" if (nuniq <= 20 and df[target].dtype in ["object","bool","int64"]) else "regression"
    else:
        task = task_opt.lower()

    # ── Dataset stats ─────────────────────────────────────────────────────────
    n_rows, n_cols = df.shape
    n_feat = n_cols - 1

    st.markdown(f"""
    <div class='stat-row'>
      <div class='stat-card' style='--c:#7c3aed'><div class='label'>Rows</div><div class='value'>{n_rows:,}</div></div>
      <div class='stat-card' style='--c:#06b6d4'><div class='label'>Features</div><div class='value'>{n_feat}</div></div>
      <div class='stat-card' style='--c:#f59e0b'><div class='label'>Target</div><div class='value'>{target}</div></div>
      <div class='stat-card' style='--c:#10b981'><div class='label'>Task</div><div class='value'>{task.title()}</div></div>
    </div>
    """, unsafe_allow_html=True)

    # ── Preprocess & run ──────────────────────────────────────────────────────
    with st.spinner(""):
        X, y = preprocess(df, target)
        results = run_models(X, y, task)

    # Filter valid
    valid = results.dropna(subset=["Accuracy" if task=="classification" else "R² Score"])
    primary = "Accuracy" if task == "classification" else "R² Score"
    best_row = valid.sort_values(primary, ascending=False).iloc[0]

    # ── Best model banner ─────────────────────────────────────────────────────
    st.markdown(f"""
    <div class='best-banner'>
      <div class='tag'>🏆 Best Performing Model</div>
      <div class='name'>{best_row['Algorithm']}</div>
      <div class='score'>{primary}: {best_row[primary]:.4f} &nbsp;|&nbsp;
                         CV Mean: {best_row.get('CV Mean', 0):.4f} &nbsp;|&nbsp;
                         Train Time: {best_row['Train Time (s)']:.4f}s</div>
    </div>
    """, unsafe_allow_html=True)

    # ── Problem statement echo ────────────────────────────────────────────────
    with st.expander("📌 Problem Statement", expanded=False):
        st.info(f'"{problem}"')

    st.divider()

    # ══════════════════════════════════════════════════════════════════════════
    # CHARTS
    # ══════════════════════════════════════════════════════════════════════════

    # ── Row 1: Bar + Scatter ──────────────────────────────────────────────────
    c1, c2 = st.columns(2)

    with c1:
        st.markdown(f"<div class='section-head'>{'Accuracy' if task=='classification' else 'R² Score'} Comparison</div>", unsafe_allow_html=True)
        st.altair_chart(chart_bar(valid, primary, primary), use_container_width=True)

    with c2:
        st.markdown(f"<div class='section-head'>Score vs Training Time</div>", unsafe_allow_html=True)
        st.altair_chart(chart_scatter(valid, primary, primary), use_container_width=True)

    # ── Row 2: Heatmap / Radar + CV ──────────────────────────────────────────
    c3, c4 = st.columns(2)

    with c3:
        if task == "classification":
            st.markdown("<div class='section-head'>Metric Heatmap (Precision / Recall / F1)</div>", unsafe_allow_html=True)
            hm_metrics = ["Accuracy", "Precision", "Recall", "F1 Score", "CV Mean"]
            st.altair_chart(chart_heatmap(valid, hm_metrics), use_container_width=True)
        else:
            st.markdown("<div class='section-head'>Multi-Metric Radar (Top 5)</div>", unsafe_allow_html=True)
            radar_metrics = ["R² Score", "CV Mean"]
            st.altair_chart(chart_radar_line(valid, radar_metrics, task), use_container_width=True)

    with c4:
        st.markdown("<div class='section-head'>5-Fold CV Scores ± Std Dev</div>", unsafe_allow_html=True)
        st.altair_chart(chart_cv(valid), use_container_width=True)

    # ── Row 3: Radar (classification) + Training Time ─────────────────────────
    c5, c6 = st.columns(2)

    with c5:
        if task == "classification":
            st.markdown("<div class='section-head'>Multi-Metric Radar (Top 5 Models)</div>", unsafe_allow_html=True)
            radar_m = ["Accuracy", "Precision", "Recall", "F1 Score", "CV Mean"]
            st.altair_chart(chart_radar_line(valid, radar_m, task), use_container_width=True)
        else:
            st.markdown("<div class='section-head'>RMSE vs MAE Scatter</div>", unsafe_allow_html=True)
            if "RMSE" in valid.columns and "MAE" in valid.columns:
                err_chart = alt.Chart(valid).mark_point(filled=True, size=100).encode(
                    x=alt.X("MAE:Q"),
                    y=alt.Y("RMSE:Q"),
                    color=alt.Color("Algorithm:N", scale=alt.Scale(range=PALETTE),
                                    legend=alt.Legend(orient="right")),
                    tooltip=["Algorithm:N", alt.Tooltip("RMSE:Q", format=".4f"),
                             alt.Tooltip("MAE:Q", format=".4f")],
                ).properties(height=340)
                st.altair_chart(err_chart, use_container_width=True)

    with c6:
        st.markdown("<div class='section-head'>Training Time Comparison</div>", unsafe_allow_html=True)
        st.altair_chart(chart_training_time(valid), use_container_width=True)

    # ── Full metrics table ────────────────────────────────────────────────────
    st.divider()
    st.markdown("<div class='section-head'>Full Metrics Table</div>", unsafe_allow_html=True)
    render_table(results, primary, task)

    # ── Raw data preview ──────────────────────────────────────────────────────
    with st.expander("🔍 Dataset Preview (first 50 rows)"):
        st.dataframe(df.head(50), use_container_width=True)

    # ── Download results ──────────────────────────────────────────────────────
    st.divider()
    csv_bytes = results.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️  Download Results CSV",
        data=csv_bytes,
        file_name="ml_comparison_results.csv",
        mime="text/csv",
        use_container_width=True,
    )

else:
    # ── Empty state ───────────────────────────────────────────────────────────
    st.markdown("""
    <div style="text-align:center; padding: 80px 20px; color: #334155;">
        <div style="font-size: 4rem; margin-bottom: 16px;">🤖</div>
        <div style="font-size: 1.3rem; font-weight: 800; color: #64748b; margin-bottom: 10px;">
            Ready to Compare Models
        </div>
        <div style="font-size: 0.9rem; color: #334155; max-width: 440px; margin: 0 auto; line-height: 1.7;">
            Fill in the <strong style="color:#7c3aed">Problem Statement</strong>, 
            upload a <strong style="color:#06b6d4">Dataset</strong>, 
            and hit <strong style="color:#10b981">Run Comparison</strong> to see 
            all ML algorithms battle it out with beautiful Altair charts.
        </div>
        <div style="margin-top: 28px; display: flex; gap: 12px; justify-content: center; flex-wrap: wrap;">
            <span style="background:#1e1e2e; border: 1px solid #334155; border-radius: 20px; padding: 6px 14px; font-size: .8rem;">📊 Bar Charts</span>
            <span style="background:#1e1e2e; border: 1px solid #334155; border-radius: 20px; padding: 6px 14px; font-size: .8rem;">🗺️ Heatmaps</span>
            <span style="background:#1e1e2e; border: 1px solid #334155; border-radius: 20px; padding: 6px 14px; font-size: .8rem;">🎯 Scatter Plots</span>
            <span style="background:#1e1e2e; border: 1px solid #334155; border-radius: 20px; padding: 6px 14px; font-size: .8rem;">🕸️ Radar Lines</span>
            <span style="background:#1e1e2e; border: 1px solid #334155; border-radius: 20px; padding: 6px 14px; font-size: .8rem;">📈 CV Error Bars</span>
        </div>
    </div>
    """, unsafe_allow_html=True)