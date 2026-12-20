import io
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve, precision_recall_curve,
                             average_precision_score, ConfusionMatrixDisplay)

st.set_page_config(page_title="Breast cancer detection with AI", page_icon="🩺", layout="wide")

MODEL_NAMES = ["Logistic Regression", "SVM (RBF)", "k-NN (k=5)", "Decision Tree", "Random Forest"]
COLORS = dict(zip(MODEL_NAMES, ["#0B3C5D", "#1ABC9C", "#E67E22", "#8E44AD", "#C0504D"]))
MALIGNANT_COLOR, BENIGN_COLOR = "#C0504D", "#4F81BD"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25,
    "axes.titleweight": "bold", "axes.titlesize": 10, "axes.edgecolor": "#8AA1B1",
})

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', 'Segoe UI', sans-serif; }
.stApp { background: #F4F7FA; }
.block-container { padding-top: 1.2rem; padding-bottom: 3rem; max-width: 1300px; }

/* Sidebar */
section[data-testid="stSidebar"] { background: linear-gradient(185deg, #0B3C5D 0%, #0E4D73 60%, #125E7F 100%); }
section[data-testid="stSidebar"] * { color: #E8F4F8; }
section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 { color: #FFFFFF; }
section[data-testid="stSidebar"] [data-testid="stFileUploader"] *,
section[data-testid="stSidebar"] [data-baseweb="select"] *,
section[data-testid="stSidebar"] input { color: #0B3C5D !important; }
.side-brand { font-size: 1.15rem; font-weight: 700; color: #FFFFFF !important; margin-bottom: 0; }
.side-sub { font-size: 0.78rem; opacity: 0.75; margin-top: 2px; }

/* Hero */
.hero { background: linear-gradient(115deg, #0B3C5D 0%, #13808A 60%, #1ABC9C 100%);
        border-radius: 18px; padding: 26px 32px; color: #FFFFFF; margin-bottom: 20px;
        box-shadow: 0 8px 24px rgba(11, 60, 93, 0.18); display: flex; justify-content: space-between;
        align-items: center; gap: 16px; }
.hero h1 { color: #FFFFFF; font-size: 1.85rem; margin: 0 0 6px 0; font-weight: 700; }
.hero p { margin: 0; opacity: 0.92; font-size: 0.98rem; }
.badge { background: rgba(255,255,255,0.18); border: 1px solid rgba(255,255,255,0.35);
         padding: 6px 12px; border-radius: 999px; font-size: 0.8rem; white-space: nowrap; }

/* KPI cards */
.kpi { background: #FFFFFF; border-radius: 14px; padding: 16px 18px; height: 100%;
       box-shadow: 0 1px 3px rgba(11, 60, 93, 0.06), 0 4px 14px rgba(11, 60, 93, 0.05);
       border-top: 4px solid #1ABC9C; }
.kpi-label { color: #64788A; font-size: 0.8rem; font-weight: 500; text-transform: uppercase; letter-spacing: 0.04em; }
.kpi-value { color: #0B3C5D; font-size: 1.6rem; font-weight: 700; margin-top: 4px; line-height: 1.2; }
.kpi-hint { color: #7F93A3; font-size: 0.8rem; margin-top: 4px; }

/* Section headers */
.section { display: flex; gap: 12px; align-items: flex-start; margin: 10px 0 6px 0; }
.section .num { background: #1ABC9C; color: #FFFFFF; border-radius: 10px; width: 30px; height: 30px;
                display: flex; align-items: center; justify-content: center; font-weight: 700; flex-shrink: 0; }
.section h3 { margin: 0; color: #0B3C5D; font-size: 1.15rem; font-weight: 700; }
.section p { margin: 2px 0 0 0; color: #64788A; font-size: 0.9rem; }

/* Panels */
.panel { background: #FFFFFF; border-radius: 14px; padding: 18px 20px; margin-bottom: 14px;
         box-shadow: 0 1px 3px rgba(11, 60, 93, 0.06), 0 4px 14px rgba(11, 60, 93, 0.05); }

/* Tabs */
.stTabs [data-baseweb="tab-list"] { gap: 6px; border-bottom: 1px solid #D9E3EB; }
.stTabs [data-baseweb="tab"] { font-weight: 600; color: #5B7083; padding: 10px 16px; }
.stTabs [aria-selected="true"] { color: #0B3C5D !important; }
.stTabs [data-baseweb="tab-highlight"] { background-color: #1ABC9C !important; }

/* Notes and buttons */
.note { background: #E9F8F5; border-left: 4px solid #1ABC9C; border-radius: 10px;
        padding: 12px 16px; color: #0B3C5D; font-size: 0.92rem; margin-bottom: 12px; }
.stDownloadButton button, .stButton button { border-radius: 10px; font-weight: 600; }
.footer { text-align: center; color: #7F93A3; font-size: 0.82rem; margin-top: 30px; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def kpi(label, value, hint=""):
    st.markdown(f'<div class="kpi"><div class="kpi-label">{label}</div>'
                f'<div class="kpi-value">{value}</div><div class="kpi-hint">{hint}</div></div>',
                unsafe_allow_html=True)


def section(num, title, desc=""):
    st.markdown(f'<div class="section"><span class="num">{num}</span><div><h3>{title}</h3>'
                f'<p>{desc}</p></div></div>', unsafe_allow_html=True)


def render_hero():
    st.markdown(
        '<div class="hero"><div><h1>Breast Cancer Classification</h1>'
        '<p>Compare five machine-learning classifiers on the Wisconsin Diagnostic dataset.</p></div>'
        '<span class="badge">Educational use only</span></div>',
        unsafe_allow_html=True)


def show(fig):
    st.pyplot(fig)
    plt.close(fig)


def build_models(seed):
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(probability=True, random_state=seed)),
        "k-NN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "Decision Tree": make_pipeline(DecisionTreeClassifier(max_depth=4, random_state=seed)),
        "Random Forest": make_pipeline(RandomForestClassifier(n_estimators=300, random_state=seed)),
    }


@st.cache_data
def prepare_data(data_bytes):
    raw = pd.read_csv(io.BytesIO(data_bytes))
    if "diagnosis" not in raw.columns:
        raise ValueError("The CSV must contain a 'diagnosis' column with values M and B.")
    data = raw.drop(columns=[c for c in ["id", "Unnamed: 32"] if c in raw.columns]).copy()
    data["diagnosis"] = data["diagnosis"].astype(str).str.strip().str.upper()
    data = data[data["diagnosis"].isin(["M", "B"])].copy()
    if data.empty:
        raise ValueError("No rows with diagnosis M or B were found.")
    y = (data["diagnosis"] == "B").astype(int)          # 0 = malignant, 1 = benign
    X = data.drop(columns=["diagnosis"]).apply(pd.to_numeric, errors="coerce")
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median(numeric_only=True)).dropna(axis=1, how="all")
    if X.shape[1] == 0:
        raise ValueError("No usable numeric feature columns were found.")
    if y.nunique() != 2:
        raise ValueError("The dataset must contain both M and B diagnosis classes.")
    return raw, X, y


@st.cache_resource(show_spinner="Training the five models...")
def train_models(data_bytes, test_size, seed):
    _, X, y = prepare_data(data_bytes)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=int(seed))
    models = build_models(int(seed))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_true = (y_test == 0).astype(int)
    rows, scores, preds = [], {}, {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        score = 1 - model.predict_proba(X_test)[:, 1]     # P(malignant)
        pred_mal = (pred == 0).astype(int)
        preds[name], scores[name] = pred, score
        cv_f1 = cross_val_score(build_models(int(seed))[name], X, y, cv=skf, scoring="f1").mean()
        rows.append({
            "Method": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision (malignant)": precision_score(y_true, pred_mal, zero_division=0),
            "Recall (malignant)": recall_score(y_true, pred_mal, zero_division=0),
            "F1 (malignant)": f1_score(y_true, pred_mal, zero_division=0),
            "AUC": roc_auc_score(y_true, score),
            "Avg. precision": average_precision_score(y_true, score),
            "CV F1 (benign)": cv_f1,
        })
    results = pd.DataFrame(rows).set_index("Method").round(4)
    return {"results": results, "models": models, "X_test": X_test, "y_test": y_test,
            "preds": preds, "scores": scores}


# ---------- Sidebar ----------
with st.sidebar:
    st.markdown('<p class="side-brand">🩺 BreastCare AI</p><p class="side-sub">Classification dashboard</p>',
                unsafe_allow_html=True)
    st.markdown("### Data")
    uploaded = st.file_uploader("Upload a different CSV (optional)", type=["csv"])
    st.markdown("### Experiment")
    test_size = st.slider("Test set size", 0.10, 0.40, 0.20, 0.05)
    seed = st.number_input("Random seed", min_value=0, value=42, step=1)
    selected_model = st.selectbox("Selected model", MODEL_NAMES)
    st.markdown("---")
    st.caption("Results update automatically when you change a setting.")

# ---------- Data source ----------
DATA_PATH = Path(__file__).resolve().parent / "data.csv"   # always next to app.py
if uploaded is not None:
    data_bytes, source = uploaded.getvalue(), f"Uploaded: {uploaded.name}"
elif DATA_PATH.exists():
    data_bytes, source = DATA_PATH.read_bytes(), "data.csv"
else:
    render_hero()
    st.markdown("""
    <div class="panel" style="text-align:center; padding: 36px 24px;">
      <h3 style="margin-bottom:6px;">Welcome</h3>
      <p style="color:#64788A; font-size:0.98rem; max-width:620px; margin:0 auto 18px auto;">
        To start, load the Wisconsin Breast Cancer dataset. The model comparison, evaluation plots
        and predictions will appear here once the data is loaded.
      </p>
      <div style="display:flex; gap:12px; justify-content:center; flex-wrap:wrap;">
        <div class="kpi" style="min-width:200px;"><div class="kpi-label">Step 1</div>
          <div class="kpi-value" style="font-size:1.05rem;">Upload a CSV</div>
          <div class="kpi-hint">Use the sidebar on the left</div></div>
        <div class="kpi" style="min-width:200px;"><div class="kpi-label">Step 2</div>
          <div class="kpi-value" style="font-size:1.05rem;">Choose settings</div>
          <div class="kpi-hint">Test size, seed and model</div></div>
        <div class="kpi" style="min-width:200px;"><div class="kpi-label">Step 3</div>
          <div class="kpi-value" style="font-size:1.05rem;">Explore results</div>
          <div class="kpi-hint">Comparison, plots and predictions</div></div>
      </div>
    </div>
    """, unsafe_allow_html=True)
    st.info("Tip: to load the file automatically, place data.csv in the same folder as app.py.")
    st.stop()

try:
    raw_data, X, y = prepare_data(data_bytes)
except ValueError as error:
    render_hero()
    st.error(str(error))
    st.stop()

T = train_models(data_bytes, test_size, seed)
results, models = T["results"], T["models"]
X_test, y_test = T["X_test"], T["y_test"]
predictions, probabilities = T["preds"], T["scores"]
true_pos = (y_test == 0).astype(int)
best_model = results["AUC"].idxmax()

# ---------- Header ----------
render_hero()

k1, k2, k3, k4 = st.columns(4)
with k1: kpi("Samples", f"{len(X):,}", source)
with k2: kpi("Features", X.shape[1], "Numeric measurements")
with k3: kpi("Malignant / Benign", f"{int((y == 0).sum())} / {int((y == 1).sum())}",
             f"{(y == 0).mean():.1%} malignant")
with k4: kpi("Best model (AUC)", best_model, f"AUC {results.loc[best_model, 'AUC']:.4f}")

st.write("")
tab_overview, tab_compare, tab_eval, tab_sample, tab_export = st.tabs(
    ["Overview", "Model comparison", "Evaluation", "Sample inspector", "Export"])

# ---------- Overview ----------
with tab_overview:
    section(1, "Dataset overview", "Preview of the data and the class balance.")
    left, right = st.columns([2, 1])
    with left:
        st.dataframe(raw_data.head(12))
    with right:
        fig, ax = plt.subplots(figsize=(4.5, 3.6))
        counts = [int((y == 0).sum()), int((y == 1).sum())]
        bars = ax.bar(["Malignant", "Benign"], counts, color=[MALIGNANT_COLOR, BENIGN_COLOR])
        for b, c in zip(bars, counts):
            ax.text(b.get_x() + b.get_width() / 2, c, str(c), ha="center", va="bottom", fontsize=9)
        ax.set_title("Class counts")
        ax.set_ylabel("Records")
        fig.tight_layout()
        show(fig)
    st.markdown('<div class="note">Label convention: <b>Malignant = 0</b>, <b>Benign = 1</b>. '
                'For evaluation, <b>malignant is the positive class</b>, because missing a '
                'malignant case is the costliest error.</div>', unsafe_allow_html=True)

# ---------- Model comparison ----------
with tab_compare:
    section(2, "Model comparison", f"Test set: {len(y_test)} records. Best value in each column is highlighted.")
    st.dataframe(results.style.format("{:.4f}").highlight_max(axis=0, color="#D5F5EC"))
    st.caption("CV F1 (benign) is 5-fold stratified cross-validation over all records, with benign as the "
               "positive class. All other metrics use the test set with malignant as the positive class.")
    st.markdown(f"**Selected model:** {selected_model}")
    rep_fig, rep_ax = plt.subplots(figsize=(8, 3.2))
    metrics = ["Accuracy", "Recall (malignant)", "F1 (malignant)", "AUC"]
    x = np.arange(len(metrics)); w = 0.16
    for i, name in enumerate(MODEL_NAMES):
        rep_ax.bar(x + (i - 2) * w, results.loc[name, metrics].values, w, label=name, color=COLORS[name])
    rep_ax.set_xticks(x); rep_ax.set_xticklabels(metrics)
    rep_ax.set_ylim(0.85, 1.0)
    rep_ax.set_title("Key metrics by model")
    rep_ax.legend(fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.12), frameon=False)
    rep_fig.tight_layout()
    show(rep_fig)

# ---------- Evaluation ----------
with tab_eval:
    section(3, "Evaluation plots", "Confusion matrix for one model, and ROC and precision-recall curves for all models.")
    left, right = st.columns(2)
    with left:
        cm_model = st.selectbox("Confusion matrix model", MODEL_NAMES,
                                index=MODEL_NAMES.index(selected_model), key="cm_model")
        pred_pos = (predictions[cm_model] == 0).astype(int)
        fig, ax = plt.subplots(figsize=(5, 4.2))
        ConfusionMatrixDisplay(confusion_matrix(true_pos, pred_pos, labels=[0, 1]),
                               display_labels=["Benign", "Malignant"]).plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"Confusion matrix: {cm_model}")
        ax.grid(False)
        fig.tight_layout()
        show(fig)
    with right:
        fig, ax = plt.subplots(figsize=(5, 4.2))
        for name in MODEL_NAMES:
            fpr, tpr, _ = roc_curve(true_pos, probabilities[name])
            ax.plot(fpr, tpr, lw=2.6 if name == selected_model else 1.3, color=COLORS[name],
                    label=f"{name} ({results.loc[name, 'AUC']:.3f})")
        ax.plot([0, 1], [0, 1], "k--", lw=0.7)
        ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
        ax.set_title("ROC curves")
        ax.legend(fontsize=6.5, loc="lower right")
        fig.tight_layout()
        show(fig)

    fig, ax = plt.subplots(figsize=(10, 3.8))
    for name in MODEL_NAMES:
        pr, rc, _ = precision_recall_curve(true_pos, probabilities[name])
        ax.plot(rc, pr, lw=2.6 if name == selected_model else 1.3, color=COLORS[name],
                label=f"{name} (AP {results.loc[name, 'Avg. precision']:.3f})")
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("Precision-recall curves")
    ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    show(fig)

# ---------- Sample inspector ----------
with tab_sample:
    section(4, "Inspect one test sample", "Choose a test record to see the prediction and its probability.")
    chosen = st.selectbox("Model", MODEL_NAMES, index=MODEL_NAMES.index(selected_model), key="sample_model")
    row_index = st.slider("Test sample row", 0, len(X_test) - 1, 0)
    p_mal = probabilities[chosen][row_index]
    predicted = "Malignant" if predictions[chosen][row_index] == 0 else "Benign"
    actual = "Malignant" if y_test.iloc[row_index] == 0 else "Benign"
    c1, c2, c3 = st.columns(3)
    with c1: kpi("Predicted class", predicted)
    with c2: kpi("Probability of malignancy", f"{p_mal:.2%}")
    with c3: kpi("Actual class", actual, "From the test data")
    st.write("")
    with st.expander("Feature values for this sample"):
        st.dataframe(X_test.iloc[[row_index]].T.rename(columns={X_test.index[row_index]: "value"}))

# ---------- Export ----------
with tab_export:
    section(5, "Export results", "Download the comparison table and the predictions for every test record.")
    pred_df = pd.DataFrame({"Actual": np.where(y_test.values == 0, "Malignant", "Benign")},
                           index=X_test.index)
    for name in MODEL_NAMES:
        pred_df[f"{name} | P(malignant)"] = np.round(probabilities[name], 4)
        pred_df[f"{name} | Predicted"] = np.where(predictions[name] == 0, "Malignant", "Benign")
    d1, d2 = st.columns(2)
    with d1:
        st.download_button("Download model comparison (CSV)", results.to_csv().encode("utf-8"),
                           file_name="model_comparison.csv", mime="text/csv", use_container_width=True)
    with d2:
        st.download_button("Download test predictions (CSV)", pred_df.to_csv().encode("utf-8"),
                           file_name="test_predictions.csv", mime="text/csv", use_container_width=True)
    st.dataframe(pred_df.head(20))

st.markdown('<div class="footer">Educational use only. Predictions are not a substitute for '
            'professional medical assessment.</div>', unsafe_allow_html=True)
