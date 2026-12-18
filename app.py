import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve, ConfusionMatrixDisplay
)

st.set_page_config(
    page_title="Breast Cancer Classification",
    page_icon="🩺",
    layout="wide"
)

st.title("🩺 Breast Cancer Classification")
st.write(
    "Compare five machine-learning classifiers and inspect their predictions. "
    "This is an educational project, not a medical diagnostic tool."
)

MODEL_NAMES = [
    "Logistic Regression",
    "SVM (RBF)",
    "k-NN (k=5)",
    "Decision Tree",
    "Random Forest",
]


def build_models(seed):
    return {
        "Logistic Regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=5000)
        ),
        "SVM (RBF)": make_pipeline(
            StandardScaler(), SVC(probability=True, random_state=seed)
        ),
        "k-NN (k=5)": make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=5)
        ),
        "Decision Tree": make_pipeline(
            DecisionTreeClassifier(max_depth=4, random_state=seed)
        ),
        "Random Forest": make_pipeline(
            RandomForestClassifier(n_estimators=300, random_state=seed)
        ),
    }


@st.cache_data
def load_csv(uploaded_file):
    return pd.read_csv(uploaded_file)


def prepare_data(raw):
    data = raw.copy()

    # Remove identifier / empty columns when they exist.
    data = data.drop(
        columns=[c for c in ["id", "Unnamed: 32"] if c in data.columns],
        errors="ignore",
    )

    if "diagnosis" not in data.columns:
        raise ValueError(
            "The CSV must contain a 'diagnosis' column with values M and B."
        )

    data["diagnosis"] = data["diagnosis"].astype(str).str.strip().str.upper()
    data = data[data["diagnosis"].isin(["M", "B"])].copy()

    if data.empty:
        raise ValueError("No rows with diagnosis M or B were found.")

    # Match the notebook's label convention: 0 = malignant, 1 = benign.
    y = (data["diagnosis"] == "B").astype(int)
    X = data.drop(columns=["diagnosis"])

    # Keep numeric model inputs and handle any missing values.
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.replace([float("inf"), float("-inf")], pd.NA)
    X = X.fillna(X.median(numeric_only=True))
    X = X.dropna(axis=1, how="all")

    if X.shape[1] == 0:
        raise ValueError("No usable numeric feature columns were found.")
    if y.nunique() != 2:
        raise ValueError("The dataset must contain both M and B diagnosis classes.")

    return X, y


st.sidebar.header("1. Load dataset")
uploaded_file = st.sidebar.file_uploader("Upload your data.csv", type=["csv"])

if uploaded_file is not None:
    raw_data = load_csv(uploaded_file)
else:
    st.sidebar.info("Upload the Wisconsin breast cancer CSV to begin.")
    st.stop()

try:
    X, y = prepare_data(raw_data)
except Exception as error:
    st.error(str(error))
    st.stop()

st.sidebar.header("2. Experiment settings")
test_size = st.sidebar.slider("Test set size", 0.10, 0.40, 0.20, 0.05)
seed = st.sidebar.number_input("Random seed", min_value=0, value=42, step=1)
selected_model = st.sidebar.selectbox("Selected model", MODEL_NAMES)

st.subheader("Dataset overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Samples", f"{len(X):,}")
c2.metric("Features", X.shape[1])
c3.metric("Malignant", int((y == 0).sum()))
c4.metric("Benign", int((y == 1).sum()))

with st.expander("Preview data"):
    st.dataframe(raw_data.head(10), use_container_width=True)

st.caption(
    "Label convention used throughout this app: Malignant = 0; Benign = 1. "
    "For evaluation, malignant is treated as the positive class."
)

if st.button("▶ Train models and show results", type="primary", use_container_width=True):
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            stratify=y,
            random_state=int(seed),
        )
    except Exception as error:
        st.error(f"Could not split the dataset: {error}")
        st.stop()

    models = build_models(int(seed))
    score_rows = []
    probabilities = {}
    predictions = {}

    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        # The malignant score is P(class 0), matching the notebook.
        malignant_score = 1 - model.predict_proba(X_test)[:, 1]

        y_true_malignant = (y_test == 0).astype(int)
        y_pred_malignant = (pred == 0).astype(int)

        predictions[name] = pred
        probabilities[name] = malignant_score

        score_rows.append({
            "Method": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision (malignant)": precision_score(
                y_true_malignant, y_pred_malignant, zero_division=0
            ),
            "Recall (malignant)": recall_score(
                y_true_malignant, y_pred_malignant, zero_division=0
            ),
            "F1 (malignant)": f1_score(
                y_true_malignant, y_pred_malignant, zero_division=0
            ),
            "AUC": roc_auc_score(y_true_malignant, malignant_score),
        })

    results = pd.DataFrame(score_rows).set_index("Method").round(4)
    model = models[selected_model]
    pred = predictions[selected_model]
    y_true_malignant = (y_test == 0).astype(int)
    y_pred_malignant = (pred == 0).astype(int)
    cm = confusion_matrix(y_true_malignant, y_pred_malignant, labels=[1, 0])

    st.session_state["results"] = results
    st.session_state["models"] = models
    st.session_state["X_test"] = X_test
    st.session_state["y_test"] = y_test
    st.session_state["predictions"] = predictions
    st.session_state["probabilities"] = probabilities
    st.session_state["selected_model"] = selected_model

if "results" in st.session_state:
    results = st.session_state["results"]
    models = st.session_state["models"]
    X_test = st.session_state["X_test"]
    y_test = st.session_state["y_test"]
    predictions = st.session_state["predictions"]
    probabilities = st.session_state["probabilities"]

    st.subheader("3. Model comparison")
    st.dataframe(
        results.style.format("{:.4f}"),
        use_container_width=True
    )

    st.subheader("4. Evaluation plots")
    left, right = st.columns(2)

    with left:
        chosen = st.selectbox(
            "Confusion matrix model",
            MODEL_NAMES,
            index=MODEL_NAMES.index(st.session_state["selected_model"]),
            key="cm_model",
        )
        true_pos = (y_test == 0).astype(int)
        pred_pos = (predictions[chosen] == 0).astype(int)
        fig, ax = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay(
            confusion_matrix(true_pos, pred_pos, labels=[0, 1]),
            display_labels=["Benign", "Malignant"],
        ).plot(ax=ax, cmap="Blues", colorbar=False)
        ax.set_title(f"Confusion Matrix — {chosen}")
        st.pyplot(fig)
        plt.close(fig)

    with right:
        fig, ax = plt.subplots(figsize=(6, 4))
        true_pos = (y_test == 0).astype(int)
        for name in MODEL_NAMES:
            fpr, tpr, _ = roc_curve(true_pos, probabilities[name])
            ax.plot(fpr, tpr, label=name)
        ax.plot([0, 1], [0, 1], "k--", linewidth=1)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("ROC Curve Comparison")
        ax.legend(fontsize=7)
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("5. Inspect one test sample")
    chosen = st.selectbox(
        "Choose a model for the sample prediction",
        MODEL_NAMES,
        index=MODEL_NAMES.index(st.session_state["selected_model"]),
        key="prediction_model",
    )
    row_index = st.slider("Test sample row", 0, len(X_test) - 1, 0)
    sample = X_test.iloc[[row_index]]
    prediction = predictions[chosen][row_index]
    p_malignant = probabilities[chosen][row_index]
    actual = "Malignant" if y_test.iloc[row_index] == 0 else "Benign"
    predicted_label = "Malignant" if prediction == 0 else "Benign"

    p1, p2, p3 = st.columns(3)
    p1.metric("Predicted class", predicted_label)
    p2.metric("Probability of malignancy", f"{p_malignant:.2%}")
    p3.metric("Actual class (test data)", actual)

    with st.expander("View this sample's feature values"):
        st.dataframe(sample, use_container_width=True)

    st.subheader("6. Download results")
    st.download_button(
        "Download model comparison (CSV)",
        data=results.to_csv().encode("utf-8"),
        file_name="model_comparison.csv",
        mime="text/csv",
    )

st.divider()
st.caption(
    "Educational use only. Model predictions are not a substitute for "
    "professional medical assessment."
)
