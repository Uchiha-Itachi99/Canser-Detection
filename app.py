import io
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import joblib
from scipy import stats
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve, precision_recall_curve,
                             average_precision_score, classification_report)

st.set_page_config(page_title="BreastCare AI", page_icon="🩺", layout="wide")

CSS = """
<style>
.stApp { background: #F4F9FB; }
section[data-testid="stSidebar"] { background: linear-gradient(180deg, #0B3C5D 0%, #145A7A 100%); }
section[data-testid="stSidebar"] * { color: #FFFFFF; }
section[data-testid="stSidebar"] [data-testid="stFileUploader"] *,
section[data-testid="stSidebar"] [data-baseweb="select"] *,
section[data-testid="stSidebar"] input { color: #0B3C5D !important; }
h1, h2, h3 { color: #0B3C5D; }
.hero { background: linear-gradient(120deg, #0B3C5D 0%, #1ABC9C 100%); color: #FFFFFF;
        border-radius: 16px; padding: 24px 30px; margin-bottom: 18px; }
.hero h1 { color: #FFFFFF; margin: 0 0 6px 0; }
.hero p { margin: 0; opacity: 0.95; }
.card { background: #FFFFFF; border-radius: 14px; padding: 16px 18px; margin-bottom: 12px;
        box-shadow: 0 2px 10px rgba(11, 60, 93, 0.08); border-left: 5px solid #1ABC9C; }
.card .label { color: #5B7083; font-size: 0.85rem; }
.card .value { color: #0B3C5D; font-size: 1.5rem; font-weight: 700; }
.step { background: #FFFFFF; border-radius: 12px; padding: 12px 14px; text-align: center;
        box-shadow: 0 2px 8px rgba(11, 60, 93, 0.07); color: #0B3C5D; font-weight: 600; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

MODEL_NAMES = ["Logistic Regression", "SVM (RBF)", "k-NN (k=5)", "Decision Tree", "Random Forest"]
PAGES = ["Home", "Dataset", "Preprocessing", "Model Training", "Model Evaluation", "Prediction"]
COLORS = dict(zip(MODEL_NAMES, ["#0B3C5D", "#1ABC9C", "#E67E22", "#8E44AD", "#C0504D"]))

# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## 🩺 BreastCare AI")
    page = st.radio("Go to", PAGES, label_visibility="collapsed")
    st.markdown("---")
    st.markdown("**Settings**")
    uploaded = st.file_uploader("Dataset CSV (optional)", type=["csv"])
    test_size = st.slider("Test set size", 0.10, 0.40, 0.20, 0.05)
    seed = st.number_input("Random seed", value=42, step=1)
    threshold = st.slider("Decision threshold", 0.05, 0.95, 0.50, 0.05,
                          help="A case is flagged malignant when P(malignant) is at or above this value.")
    model_name = st.selectbox("Model for details", MODEL_NAMES)

def card(label, value):
    st.markdown(f'<div class="card"><div class="label">{label}</div>'
                f'<div class="value">{value}</div></div>', unsafe_allow_html=True)

def show(fig):
    st.pyplot(fig)
    plt.close(fig)

# ---------- Data ----------
try:
    csv_bytes = uploaded.getvalue() if uploaded is not None else open("data.csv", "rb").read()
except FileNotFoundError:
    st.error("data.csv was not found. Put it in the same folder as app.py, or upload a CSV in the sidebar.")
    st.stop()

@st.cache_data
def prepare(data):
    raw = pd.read_csv(io.BytesIO(data))
    if "diagnosis" not in raw.columns:
        raise ValueError("The file must contain a 'diagnosis' column (M or B).")
    df = raw.drop(columns=[c for c in ["id", "Unnamed: 32"] if c in raw.columns]).copy()
    df["diagnosis"] = df["diagnosis"].astype(str).str.strip()
    y = (df["diagnosis"] == "B").astype(int)     # 0 = malignant, 1 = benign
    X = df.drop(columns=["diagnosis"])
    return raw, X, y

try:
    raw, X, y = prepare(csv_bytes)
except ValueError as e:
    st.error(str(e))
    st.stop()

FEATURES = list(X.columns)

def build_models():
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000)),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(probability=True, random_state=42)),
        "k-NN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "Decision Tree": make_pipeline(DecisionTreeClassifier(max_depth=4, random_state=42)),
        "Random Forest": make_pipeline(RandomForestClassifier(n_estimators=300, random_state=42)),
    }

@st.cache_resource(show_spinner="Training the five models...")
def train_all(data, test_size, seed):
    _, X_all, y_all = prepare(data)
    Xtr, Xte, ytr, yte = train_test_split(X_all, y_all, test_size=test_size,
                                          stratify=y_all, random_state=int(seed))
    models = build_models()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores, cv = {}, {}
    for name, model in models.items():
        model.fit(Xtr, ytr)
        scores[name] = 1 - model.predict_proba(Xte)[:, 1]      # P(malignant)
        cv[name] = cross_val_score(build_models()[name], X_all, y_all, cv=skf, scoring="f1").mean()
    # Scaling comparison (same split)
    scaling_rows = []
    bases = {"Logistic Regression": LogisticRegression(max_iter=5000),
             "k-NN (k=5)": KNeighborsClassifier(n_neighbors=5),
             "SVM (RBF)": SVC()}
    scalers = {"No scaling": None, "StandardScaler": StandardScaler(), "MinMaxScaler": MinMaxScaler()}
    for bname, base in bases.items():
        for sname, sc in scalers.items():
            m = base if sc is None else make_pipeline(sc, base)
            m.fit(Xtr, ytr)
            p = m.predict(Xte)
            scaling_rows.append({"Method": bname, "Scaling": sname,
                                 "Accuracy": accuracy_score(yte, p),
                                 "F1 (malignant)": f1_score(yte == 0, p == 0)})
    return {"models": models, "Xtr": Xtr, "Xte": Xte, "ytr": ytr, "yte": yte,
            "scores": scores, "cv": cv, "scaling": pd.DataFrame(scaling_rows)}

T = train_all(csv_bytes, test_size, seed)
yte, Xte = T["yte"], T["Xte"]
true_pos = (yte == 0).astype(int)              # malignant = 1 for metrics

def evaluate(th):
    rows = []
    for name in MODEL_NAMES:
        s = T["scores"][name]
        pred_pos = (s >= th).astype(int)
        rows.append({"Method": name,
                     "Accuracy": accuracy_score(true_pos, pred_pos),
                     "Precision (malignant)": precision_score(true_pos, pred_pos, zero_division=0),
                     "Recall (malignant)": recall_score(true_pos, pred_pos, zero_division=0),
                     "F1 (malignant)": f1_score(true_pos, pred_pos, zero_division=0),
                     "AUC": roc_auc_score(true_pos, s),
                     "Avg. precision": average_precision_score(true_pos, s),
                     "CV F1 (benign)": T["cv"][name]})
    return pd.DataFrame(rows).set_index("Method").round(4)

def confusion(name, th):
    """Rows: actual benign, actual malignant. Columns: predicted benign, predicted malignant."""
    pred_pos = (T["scores"][name] >= th).astype(int)
    tn, fp, fn, tp = confusion_matrix(true_pos, pred_pos, labels=[0, 1]).ravel()
    return np.array([[tn, fp], [fn, tp]])

def importance(model):
    est = model[-1]
    if hasattr(est, "coef_"):
        return pd.Series(est.coef_[0], index=FEATURES), "Coefficient on standardized features (positive = toward benign)"
    if hasattr(est, "feature_importances_"):
        return pd.Series(est.feature_importances_, index=FEATURES), "Feature importance (impurity decrease)"
    return None, None

results = evaluate(threshold)
best_model = results["AUC"].idxmax()

# ---------- Pages ----------
def page_home():
    st.markdown('<div class="hero"><h1>Breast Cancer Classification</h1>'
                '<p>Compare five machine learning models for classifying breast masses as malignant or benign.</p>'
                '</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1: card("Patients", f"{len(X)}")
    with c2: card("Features", f"{X.shape[1]}")
    with c3: card("Models compared", "5")
    with c4: card("Best model (AUC)", f"{best_model}<br><span style='font-size:1rem'>AUC {results.loc[best_model, 'AUC']:.4f}</span>")
    st.subheader("Project workflow")
    steps = ["1. Dataset", "2. Preprocessing", "3. Model training", "4. Evaluation", "5. Prediction"]
    for col, s in zip(st.columns(5), steps):
        col.markdown(f'<div class="step">{s}</div>', unsafe_allow_html=True)
    st.subheader("About")
    st.write("This dashboard follows the data mining project. It cleans the Breast Cancer Wisconsin (Diagnostic) "
             "dataset, checks outliers, scales features where required, trains Logistic Regression, SVM, k-NN, "
             "Decision Tree and Random Forest, and compares them using accuracy, precision, recall, F1, AUC and "
             "cross-validation.")
    st.markdown('<div class="note"><b>Important:</b> This tool is for education and research. It is not a '
                'medical diagnostic device and must not replace clinical judgement.</div>', unsafe_allow_html=True)

def page_dataset():
    st.title("Dataset")
    cnt = y.value_counts()
    c1, c2, c3 = st.columns(3)
    with c1: card("Records", f"{len(X)}")
    with c2: card("Malignant", f"{int((y == 0).sum())} ({(y == 0).mean():.1%})")
    with c3: card("Benign", f"{int((y == 1).sum())} ({(y == 1).mean():.1%})")
    st.subheader("Preview")
    st.dataframe(raw.head(20))
    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(5, 3.6))
        ax.bar(["Malignant", "Benign"], [cnt[0], cnt[1]], color=["#C0504D", "#4F81BD"])
        ax.set_title("Class counts")
        show(fig)
    with right:
        fig, ax = plt.subplots(figsize=(5, 3.6))
        ax.pie([cnt[0], cnt[1]], labels=["Malignant", "Benign"], autopct="%1.1f%%",
               colors=["#C0504D", "#4F81BD"], startangle=90)
        ax.set_title("Class share")
        show(fig)
    st.subheader("Feature distribution by class")
    feat = st.selectbox("Feature", FEATURES, index=0)
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.hist([X.loc[y == 0, feat], X.loc[y == 1, feat]], bins=30, label=["Malignant", "Benign"],
            color=["#C0504D", "#4F81BD"])
    ax.set_title(feat); ax.legend()
    show(fig)
    st.subheader("Descriptive statistics")
    st.dataframe(X.describe().T.round(3))

def page_preprocessing():
    st.title("Preprocessing")
    st.subheader("Data cleaning")
    cleaning = pd.DataFrame([
        ["Missing values", int(X.isnull().sum().sum()), "None found, no imputation needed"],
        ["Duplicate rows", int(X.duplicated().sum()), "None removed"],
        ["Constant columns", len([c for c in X.columns if X[c].nunique() <= 1]), "None to remove"],
        ["Identifier / empty columns", int(raw.shape[1] - X.shape[1] - 1), "Dropped (id, Unnamed: 32)"],
        ["Label encoding", "M / B", "Malignant = 0, Benign = 1"],
    ], columns=["Check", "Result", "Action"])
    st.dataframe(cleaning, hide_index=True)

    st.subheader("Outlier check (kept, not removed)")
    rows = []
    for c in FEATURES:
        q1, q3 = X[c].quantile([0.25, 0.75]); iqr = q3 - q1
        rows.append({"Feature": c,
                     "IQR outliers": int(((X[c] < q1 - 1.5 * iqr) | (X[c] > q3 + 1.5 * iqr)).sum()),
                     "|z| > 3": int((np.abs(stats.zscore(X[c])) > 3).sum()),
                     "Skewness": round(float(X[c].skew()), 2)})
    outliers = pd.DataFrame(rows).sort_values("IQR outliers", ascending=False)
    st.dataframe(outliers, hide_index=True)

    st.subheader("Q-Q plot (normality check)")
    feat = st.selectbox("Feature for Q-Q plot", FEATURES, index=FEATURES.index("area_mean"))
    fig, ax = plt.subplots(figsize=(5, 4))
    stats.probplot(X[feat], dist="norm", plot=ax)
    ax.set_title(f"Q-Q plot: {feat}")
    show(fig)

    st.subheader("Box plots: before and after standardization")
    chosen = st.multiselect("Features", FEATURES,
                            default=["radius_mean", "texture_mean", "area_mean", "perimeter_worst"])
    if chosen:
        Xz = (X[chosen] - X[chosen].mean()) / X[chosen].std()
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        axes[0].boxplot([X[c] for c in chosen], tick_labels=chosen)
        axes[0].set_title("Before scaling"); axes[0].tick_params(axis="x", labelrotation=20)
        axes[1].boxplot([Xz[c] for c in chosen], tick_labels=chosen)
        axes[1].set_title("After standardization"); axes[1].tick_params(axis="x", labelrotation=20)
        fig.tight_layout()
        show(fig)

    st.subheader("Effect of scaling on test accuracy")
    st.dataframe(T["scaling"].round(4), hide_index=True)

def page_training():
    st.title("Model Training")
    st.subheader("Models and pipelines")
    st.dataframe(pd.DataFrame([
        ["Logistic Regression", "StandardScaler + LogisticRegression", "Yes", "max_iter = 5000"],
        ["SVM (RBF)", "StandardScaler + SVC", "Yes", "RBF kernel, probability = True"],
        ["k-NN (k=5)", "StandardScaler + KNeighborsClassifier", "Yes", "k = 5"],
        ["Decision Tree", "DecisionTreeClassifier", "No (not needed)", "max_depth = 4"],
        ["Random Forest", "RandomForestClassifier", "No (not needed)", "300 trees"],
    ], columns=["Model", "Pipeline", "Scaling", "Settings"]), hide_index=True)
    c1, c2, c3 = st.columns(3)
    with c1: card("Training records", f"{len(T['ytr'])}")
    with c2: card("Test records", f"{len(yte)}")
    with c3: card(f"CV F1 (benign), {model_name}", f"{T['cv'][model_name]:.4f}")

    st.subheader(f"Feature importance: {model_name}")
    imp, label = importance(T["models"][model_name])
    if imp is None:
        st.info("This model does not expose feature importances. Choose Logistic Regression, Decision Tree or Random Forest.")
    else:
        top = imp.reindex(imp.abs().sort_values(ascending=False).index).head(15)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.barh(top.index[::-1], top.values[::-1], color="#1ABC9C")
        ax.set_title(label, fontsize=10)
        ax.tick_params(axis="y", labelsize=8)
        fig.tight_layout()
        show(fig)

    st.subheader("Download the trained model")
    buf = io.BytesIO()
    joblib.dump(T["models"][model_name], buf)
    st.download_button("Download selected model (.joblib)", buf.getvalue(),
                       file_name=f"{model_name.lower().replace(' ', '_').replace('(', '').replace(')', '')}.joblib")

def page_evaluation():
    st.title("Model Evaluation")
    st.info(f"Decision threshold = {threshold:.2f} | Test size = {test_size:.0%} | Seed = {int(seed)} | "
            f"Test records = {len(yte)}")
    st.subheader("Model comparison (test set)")
    st.dataframe(results)
    st.download_button("Download comparison (CSV)", results.to_csv().encode(), "model_comparison.csv", "text/csv")

    st.subheader(f"Classification report: {model_name}")
    pred_label = np.where(T["scores"][model_name] >= threshold, 0, 1)
    rep = pd.DataFrame(classification_report(yte, pred_label, labels=[0, 1],
                                             target_names=["Malignant", "Benign"],
                                             output_dict=True, zero_division=0)).T.round(4)
    st.dataframe(rep)

    st.subheader("Confusion matrices")
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    axes = axes.ravel()
    for ax, name in zip(axes, MODEL_NAMES):
        mat = confusion(name, threshold)
        ax.imshow(mat, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, mat[i, j], ha="center", va="center", fontsize=13,
                        color="white" if mat[i, j] > mat.max() / 2 else "black")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred benign", "Pred malignant"], fontsize=8)
        ax.set_yticks([0, 1]); ax.set_yticklabels(["Actual benign", "Actual malignant"], fontsize=8)
        ax.set_title(name, fontsize=10)
    axes[-1].axis("off")
    fig.tight_layout()
    show(fig)

    st.subheader("ROC and precision-recall curves")
    left, right = st.columns(2)
    fig1, ax1 = plt.subplots(figsize=(6, 4.5))
    fig2, ax2 = plt.subplots(figsize=(6, 4.5))
    for name in MODEL_NAMES:
        s = T["scores"][name]
        fpr, tpr, _ = roc_curve(true_pos, s)
        pr, rc, _ = precision_recall_curve(true_pos, s)
        lw = 2.8 if name == model_name else 1.3
        ax1.plot(fpr, tpr, lw=lw, color=COLORS[name], label=f"{name} ({results.loc[name, 'AUC']:.3f})")
        ax2.plot(rc, pr, lw=lw, color=COLORS[name], label=f"{name} ({results.loc[name, 'Avg. precision']:.3f})")
    ax1.plot([0, 1], [0, 1], "k--", lw=0.7)
    ax1.set_xlabel("False positive rate"); ax1.set_ylabel("True positive rate"); ax1.set_title("ROC curves")
    ax1.legend(fontsize=7, loc="lower right")
    ax2.set_xlabel("Recall"); ax2.set_ylabel("Precision"); ax2.set_title("Precision-recall curves")
    ax2.legend(fontsize=7, loc="lower left")
    with left: show(fig1)
    with right: show(fig2)

def page_prediction():
    st.title("Prediction")
    model = T["models"][model_name]
    st.caption(f"Model: {model_name} | Threshold: {threshold:.2f} (cases with P(malignant) at or above this are flagged malignant)")

    st.subheader("Single case from the test set")
    idx = st.number_input("Test row number", min_value=0, max_value=len(Xte) - 1, value=0, step=1)
    sample = Xte.iloc[[int(idx)]]
    p_mal = 1 - model.predict_proba(sample)[0, 1]
    label = "Malignant" if p_mal >= threshold else "Benign"
    actual = "Malignant" if yte.iloc[int(idx)] == 0 else "Benign"
    c1, c2, c3 = st.columns(3)
    with c1: card("Prediction", label)
    with c2: card("P(malignant)", f"{p_mal:.2%}")
    with c3: card("Actual diagnosis", actual)
    with st.expander("Show the 30 measurements for this case"):
        st.dataframe(sample.T.rename(columns={sample.index[0]: "value"}))

    st.subheader("Batch prediction from a CSV file")
    st.write("Upload a CSV with the same 30 measurement columns (an `id` column is optional).")
    batch = st.file_uploader("New cases (CSV)", type=["csv"], key="batch")
    if batch is not None:
        new = pd.read_csv(batch)
        missing = [c for c in FEATURES if c not in new.columns]
        if missing:
            st.error(f"Missing columns: {', '.join(missing)}")
        else:
            p = 1 - model.predict_proba(new[FEATURES])[:, 1]
            out = new[[c for c in ["id"] if c in new.columns]].copy()
            out["P(malignant)"] = np.round(p, 4)
            out["Prediction"] = np.where(p >= threshold, "Malignant", "Benign")
            st.dataframe(out)
            st.download_button("Download predictions (CSV)", out.to_csv(index=False).encode(),
                               "predictions.csv", "text/csv")

# ---------- Router ----------
{"Home": page_home, "Dataset": page_dataset, "Preprocessing": page_preprocessing,
 "Model Training": page_training, "Model Evaluation": page_evaluation,
 "Prediction": page_prediction}[page]()
