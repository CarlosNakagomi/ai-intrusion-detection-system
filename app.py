import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="AI Intrusion Detection System Dashboard",
    page_icon="🛡️",
    layout="wide",
)


BASE_DIR = Path(__file__).resolve().parent
OUTPUTS_DIR = BASE_DIR / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
METRICS_DIR = OUTPUTS_DIR / "metrics"
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
MODEL_ARTIFACT_PATH = MODELS_DIR / "random_forest.joblib"
CONFUSION_PATH = METRICS_DIR / "confusion_matrix.csv"
FEATURE_IMPORTANCE_PATH = METRICS_DIR / "feature_importance.csv"
DEFAULT_DATASET_PATH = DATA_DIR / "processed" / "intrusion_detection.csv"


def _find_first_existing_file(candidates: list[Path]) -> Path | None:
    for path in candidates:
        if path.exists():
            return path
    return None


def _read_dataset_from_path(dataset_path: Path) -> pd.DataFrame | None:
    try:
        if dataset_path.suffix.lower() == ".csv":
            return pd.read_csv(dataset_path)
        if dataset_path.suffix.lower() in {".xlsx", ".xls"}:
            return pd.read_excel(dataset_path)
        return None
    except Exception:
        return None


def _read_dataset_from_upload(uploaded_file) -> pd.DataFrame | None:
    try:
        suffix = Path(uploaded_file.name).suffix.lower()
        if suffix == ".csv":
            return pd.read_csv(uploaded_file)
        if suffix in {".xlsx", ".xls"}:
            return pd.read_excel(uploaded_file)
        return None
    except Exception:
        return None


def load_active_dataset() -> tuple[pd.DataFrame | None, str, str | None]:
    """
    Load the active dataset for the app:
    - Default project dataset when no upload is provided.
    - Uploaded dataset when the user provides one.
    """
    st.sidebar.markdown("### Dataset Input")
    uploaded_file = st.sidebar.file_uploader(
        "Upload your dataset (CSV or Excel)",
        type=["csv", "xlsx", "xls"],
        key="dataset_uploader",
    )

    if uploaded_file is not None:
        upload_signature = f"{uploaded_file.name}:{uploaded_file.size}"
        if st.session_state.get("active_dataset_signature") != upload_signature:
            uploaded_df = _read_dataset_from_upload(uploaded_file)
            if uploaded_df is not None:
                st.session_state["active_dataset_df"] = uploaded_df
                st.session_state["active_dataset_signature"] = upload_signature
                st.session_state["active_dataset_source"] = "uploaded"
                st.session_state["active_dataset_name"] = uploaded_file.name
            else:
                st.sidebar.error("Unable to read uploaded file. Please upload a valid CSV or Excel file.")
        if "active_dataset_df" in st.session_state and st.session_state.get("active_dataset_source") == "uploaded":
            st.sidebar.success("Custom dataset uploaded successfully.")
            st.sidebar.caption(f"File: `{st.session_state.get('active_dataset_name', 'uploaded_file')}`")
            return (
                st.session_state["active_dataset_df"],
                f"Source: Uploaded dataset - {st.session_state.get('active_dataset_name', 'uploaded_file')}",
                st.session_state.get("active_dataset_name"),
            )

    if "active_dataset_df" not in st.session_state or st.session_state.get("active_dataset_source") != "default":
        default_candidates = [
            DEFAULT_DATASET_PATH,
            DATA_DIR / "processed" / "intrusion_dataset.csv",
            DATA_DIR / "processed" / "dataset.csv",
            DATA_DIR / "raw" / "intrusion_dataset.csv",
            DATA_DIR / "raw" / "dataset.csv",
        ]
        default_path = _find_first_existing_file(default_candidates)
        if default_path is None:
            return None, "Source: Dataset not found", None
        default_df = _read_dataset_from_path(default_path)
        if default_df is None:
            return None, "Source: Dataset not found", None
        st.session_state["active_dataset_df"] = default_df
        st.session_state["active_dataset_source"] = "default"
        st.session_state["active_dataset_name"] = default_path.name
        st.session_state["active_dataset_signature"] = f"default:{default_path}"

    return (
        st.session_state["active_dataset_df"],
        "Source: Default project dataset",
        st.session_state.get("active_dataset_name"),
    )


def load_optional_metrics() -> dict:
    """Try to load saved model metrics from JSON or CSV."""
    metrics = {}

    json_candidates = [
        METRICS_DIR / "model_metrics.json",
        METRICS_DIR / "random_forest_metrics.json",
    ]
    json_path = _find_first_existing_file(json_candidates)
    if json_path is not None:
        try:
            with json_path.open("r", encoding="utf-8") as file:
                loaded = json.load(file)
            if isinstance(loaded, dict):
                metrics.update(loaded)
        except Exception:
            pass

    csv_candidates = [
        METRICS_DIR / "model_metrics.csv",
        METRICS_DIR / "results.csv",
    ]
    csv_path = _find_first_existing_file(csv_candidates)
    if csv_path is not None and not metrics:
        try:
            csv_df = pd.read_csv(csv_path)
            if not csv_df.empty:
                first_row = csv_df.iloc[0].to_dict()
                metrics.update(first_row)
        except Exception:
            pass

    return metrics


def load_confusion_matrix() -> pd.DataFrame | None:
    if not CONFUSION_PATH.exists():
        return None
    try:
        return pd.read_csv(CONFUSION_PATH, index_col=0)
    except Exception:
        return None


def load_feature_importance() -> pd.DataFrame | None:
    if not FEATURE_IMPORTANCE_PATH.exists():
        return None
    try:
        df = pd.read_csv(FEATURE_IMPORTANCE_PATH)
        if {"feature", "importance"}.issubset(df.columns):
            return df.sort_values("importance", ascending=False)
    except Exception:
        return None
    return None


def model_file_exists() -> bool:
    candidates = [
        MODELS_DIR / "random_forest.pkl",
        MODELS_DIR / "model.pkl",
        MODELS_DIR / "random_forest.joblib",
        MODELS_DIR / "model.joblib",
    ]
    return _find_first_existing_file(candidates) is not None


@st.cache_resource
def load_trained_model():
    if not MODEL_ARTIFACT_PATH.exists():
        return None
    try:
        return joblib.load(MODEL_ARTIFACT_PATH)
    except Exception:
        return None


def _metric_value(metrics: dict, key: str) -> str:
    value = metrics.get(key)
    if value is None:
        return "N/A"
    try:
        return f"{float(value):.4f}"
    except (TypeError, ValueError):
        return str(value)


def render_project_overview() -> None:
    st.title("AI Intrusion Detection System")
    st.subheader("Portfolio Dashboard")

    st.markdown(
        """
This dashboard summarizes an applied cybersecurity machine learning workflow for intrusion detection.
It is designed to showcase project structure, analytical workflow, and model evaluation in a recruiter-friendly format.
        """
    )

    col1, col2, col3 = st.columns(3)
    col1.metric("Primary Model", "Random Forest")
    col2.metric("Domain", "Cybersecurity")
    col3.metric("Pipeline Focus", "EDA + ML Evaluation")

    st.info(
        "This app intentionally avoids hardcoded model results. "
        "Metrics and prediction outputs appear only when saved artifacts are available."
    )


def render_dataset_overview(dataset: pd.DataFrame | None, source_label: str) -> None:
    st.title("Dataset Overview")

    if dataset is None:
        st.warning("No dataset file detected for dashboard rendering.")
        st.markdown(
            """
**TODO:** Add a processed dataset file, for example:
- `data/processed/intrusion_dataset.csv` or
- `data/processed/dataset.csv`
- Or generate synthetic demo data:
  - `python scripts/generate_synthetic_dataset.py`

Once available, this section will automatically display shape, preview, and column-level summaries.
            """
        )
        return

    st.success("Dataset loaded successfully.")
    st.caption(source_label)

    rows, cols = dataset.shape

    c1, c2 = st.columns(2)
    c1.metric("Rows", f"{rows:,}")
    c2.metric("Columns", f"{cols:,}")

    st.subheader("Sample Records")
    st.dataframe(dataset.head(20), use_container_width=True)

    st.subheader("Class Distribution (`label`)")
    if "label" in dataset.columns:
        label_counts = dataset["label"].value_counts().sort_index()
        label_df = label_counts.rename(index={0: "Normal (0)", 1: "Intrusion (1)"})
        st.bar_chart(label_df)
        label_pct = (label_counts / label_counts.sum() * 100).round(2)
        dist_df = pd.DataFrame(
            {
                "class": label_df.index,
                "count": label_counts.values,
                "percent": label_pct.values,
            }
        )
        st.dataframe(dist_df, use_container_width=True)
    else:
        st.info("`label` column not found in dataset.")

    st.subheader("Column Summary")
    summary_df = pd.DataFrame(
        {
            "column": dataset.columns,
            "dtype": dataset.dtypes.astype(str).values,
            "missing_values": dataset.isna().sum().values,
        }
    )
    st.dataframe(summary_df, use_container_width=True)


def render_eda_section(dataset: pd.DataFrame | None, source_label: str) -> None:
    st.title("EDA Visualizations")

    st.markdown("Use this section to present key exploratory findings for intrusion behavior patterns.")
    st.caption(source_label)

    available_images = []
    if FIGURES_DIR.exists():
        for ext in ("*.png", "*.jpg", "*.jpeg"):
            available_images.extend(sorted(FIGURES_DIR.glob(ext)))

    if available_images:
        st.success("Loaded EDA figures from `outputs/figures`.")
        for image_path in available_images[:8]:
            st.image(str(image_path), caption=image_path.name, use_container_width=True)
    elif dataset is not None:
        required_cols = {
            "label",
            "protocol_type",
            "anomaly_score",
            "failed_logins",
            "src_bytes",
            "dst_bytes",
        }
        if not required_cols.issubset(dataset.columns):
            st.warning("Dataset does not include all expected EDA columns.")
            st.write("Missing:", sorted(list(required_cols - set(dataset.columns))))
            return

        st.subheader("Class Distribution")
        class_counts = dataset["label"].value_counts().sort_index().rename(index={0: "Normal (0)", 1: "Intrusion (1)"})
        st.bar_chart(class_counts)

        st.subheader("Protocol Type Distribution")
        protocol_counts = dataset["protocol_type"].value_counts()
        st.bar_chart(protocol_counts)

        st.subheader("Anomaly Score Distribution by Label")
        fig1, ax1 = plt.subplots(figsize=(8, 4))
        normal_scores = dataset.loc[dataset["label"] == 0, "anomaly_score"]
        intr_scores = dataset.loc[dataset["label"] == 1, "anomaly_score"]
        ax1.hist(normal_scores, bins=30, alpha=0.7, label="Normal (0)")
        ax1.hist(intr_scores, bins=30, alpha=0.7, label="Intrusion (1)")
        ax1.set_xlabel("Anomaly Score")
        ax1.set_ylabel("Frequency")
        ax1.legend()
        st.pyplot(fig1)

        st.subheader("Failed Logins by Label")
        fig2, ax2 = plt.subplots(figsize=(8, 4))
        normal_failed = dataset.loc[dataset["label"] == 0, "failed_logins"]
        intr_failed = dataset.loc[dataset["label"] == 1, "failed_logins"]
        ax2.boxplot(
            [normal_failed, intr_failed],
            labels=["Normal (0)", "Intrusion (1)"],
        )
        ax2.set_ylabel("Failed Logins")
        st.pyplot(fig2)

        st.subheader("`src_bytes` vs `dst_bytes` (Sample Scatter)")
        scatter_sample = dataset.sample(n=min(len(dataset), 1500), random_state=42)
        fig3, ax3 = plt.subplots(figsize=(8, 5))
        normal_data = scatter_sample[scatter_sample["label"] == 0]
        intr_data = scatter_sample[scatter_sample["label"] == 1]
        ax3.scatter(normal_data["src_bytes"], normal_data["dst_bytes"], alpha=0.35, s=14, label="Normal (0)")
        ax3.scatter(intr_data["src_bytes"], intr_data["dst_bytes"], alpha=0.35, s=14, label="Intrusion (1)")
        ax3.set_xlabel("src_bytes")
        ax3.set_ylabel("dst_bytes")
        ax3.set_xscale("log")
        ax3.set_yscale("log")
        ax3.legend()
        st.pyplot(fig3)
    else:
        st.warning("No EDA artifacts found and no dataset is loaded.")
        st.markdown(
            """
**TODO:** Export notebook figures to `outputs/figures/` to populate this section.
Recommended visuals:
- Class distribution
- Correlation heatmap
- Feature importance
- Confusion matrix and ROC plots
            """
        )


def render_model_performance(metrics: dict) -> None:
    st.title("Model Performance")

    if not metrics:
        st.warning("No saved metrics found.")
        st.markdown(
            """
**TODO:** Save validated model results from notebooks into:
- `outputs/metrics/model_metrics.json` or
- `outputs/metrics/model_metrics.csv`

Example JSON format:
```json
{
  "model": "RandomForestClassifier",
  "accuracy": "TODO",
  "precision": "TODO",
  "recall": "TODO",
  "f1_score": "TODO",
  "roc_auc": "TODO"
}
```
            """
        )
        return

    st.success("Loaded saved metrics.")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Accuracy", _metric_value(metrics, "accuracy"))
    c2.metric("Precision", _metric_value(metrics, "precision"))
    c3.metric("Recall", _metric_value(metrics, "recall"))
    c4.metric("F1 Score", _metric_value(metrics, "f1_score"))
    c5.metric("ROC AUC", _metric_value(metrics, "roc_auc"))

    st.dataframe(pd.DataFrame([metrics]), use_container_width=True)
    st.caption("Metrics are displayed exactly as provided by saved artifact files.")

    confusion_df = load_confusion_matrix()
    st.subheader("Confusion Matrix")
    if confusion_df is not None:
        st.dataframe(confusion_df, use_container_width=True)
        st.bar_chart(confusion_df)
    else:
        st.info("No `outputs/metrics/confusion_matrix.csv` found.")

    importance_df = load_feature_importance()
    st.subheader("Feature Importance")
    if importance_df is not None:
        top_features = importance_df.head(20).set_index("feature")
        st.bar_chart(top_features["importance"])
        st.dataframe(importance_df.head(30), use_container_width=True)
    else:
        st.info("No `outputs/metrics/feature_importance.csv` found.")


def render_prediction_demo(dataset: pd.DataFrame | None) -> None:
    st.title("Prediction / Demo")

    st.markdown("Enter sample values to simulate an inference request.")
    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        duration = c1.number_input("duration", min_value=0.0, value=10.0, step=1.0)
        src_bytes = c2.number_input("src_bytes", min_value=0, value=5000, step=100)
        dst_bytes = c3.number_input("dst_bytes", min_value=0, value=4500, step=100)

        c4, c5, c6 = st.columns(3)
        count = c4.number_input("count", min_value=1, max_value=255, value=15, step=1)
        srv_count = c5.number_input("srv_count", min_value=1, max_value=255, value=10, step=1)
        dst_host_count = c6.number_input("dst_host_count", min_value=1, max_value=255, value=120, step=1)

        c7, c8, c9 = st.columns(3)
        dst_host_srv_count = c7.number_input("dst_host_srv_count", min_value=1, max_value=255, value=90, step=1)
        same_srv_rate = c8.slider("same_srv_rate", min_value=0.0, max_value=1.0, value=0.8)
        diff_srv_rate = c9.slider("diff_srv_rate", min_value=0.0, max_value=1.0, value=0.2)

        c10, c11, c12 = st.columns(3)
        dst_host_same_srv_rate = c10.slider(
            "dst_host_same_srv_rate", min_value=0.0, max_value=1.0, value=0.75
        )
        dst_host_diff_srv_rate = c11.slider(
            "dst_host_diff_srv_rate", min_value=0.0, max_value=1.0, value=0.25
        )
        failed_logins = c4.number_input("failed_logins", min_value=0, value=0, step=1)
        logged_in = c12.selectbox("logged_in", [0, 1], index=1)

        c13, c14, c15 = st.columns(3)
        urgent = c13.number_input("urgent", min_value=0, max_value=5, value=0, step=1)
        hot = c14.number_input("hot", min_value=0, max_value=30, value=0, step=1)
        num_compromised = c15.number_input("num_compromised", min_value=0, max_value=30, value=0, step=1)

        c16, c17, c18 = st.columns(3)
        anomaly_score = c16.slider("anomaly_score", min_value=0.0, max_value=1.0, value=0.25)
        protocol_type = c17.selectbox("protocol_type", ["tcp", "udp", "icmp"], index=0)
        service = c18.selectbox(
            "service", ["http", "https", "dns", "smtp", "ssh", "ftp", "other"], index=0
        )

        flag = st.selectbox("flag", ["SF", "S0", "REJ", "RSTO", "RSTR", "SH"], index=0)

        submit = st.form_submit_button("Run Prediction")

    model = load_trained_model()
    has_model = model is not None
    if not has_model:
        if submit:
            st.warning(
                "Prediction is disabled because no trained model artifact was found. "
                "Add `models/random_forest.pkl` or `models/random_forest.joblib` to enable inference."
            )
            st.write(
                "Captured input payload:",
                {
                    "duration": duration,
                    "src_bytes": src_bytes,
                    "dst_bytes": dst_bytes,
                    "failed_logins": failed_logins,
                    "logged_in": logged_in,
                    "anomaly_score": anomaly_score,
                    "protocol_type": protocol_type,
                    "service": service,
                    "flag": flag,
                },
            )
        else:
            st.info(
                "Prediction is currently disabled until a trained model artifact is added to `models/`."
            )
        return

    st.success("Model artifact detected. Demo prediction is enabled.")

    input_payload = {
        "duration": duration,
        "protocol_type": protocol_type,
        "service": service,
        "flag": flag,
        "src_bytes": src_bytes,
        "dst_bytes": dst_bytes,
        "count": count,
        "srv_count": srv_count,
        "same_srv_rate": same_srv_rate,
        "diff_srv_rate": diff_srv_rate,
        "dst_host_count": dst_host_count,
        "dst_host_srv_count": dst_host_srv_count,
        "dst_host_same_srv_rate": dst_host_same_srv_rate,
        "dst_host_diff_srv_rate": dst_host_diff_srv_rate,
        "failed_logins": failed_logins,
        "logged_in": logged_in,
        "urgent": urgent,
        "hot": hot,
        "num_compromised": num_compromised,
        "anomaly_score": anomaly_score,
    }

    if submit:
        input_df = pd.DataFrame([input_payload])
        try:
            prediction = int(model.predict(input_df)[0])
            predicted_class = "Intrusion" if prediction == 1 else "Normal"
            st.subheader(f"Predicted Class: **{predicted_class} ({prediction})**")

            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(input_df)[0]
                intrusion_proba = float(proba[1]) if len(proba) > 1 else float(proba[0])
                st.write(f"Intrusion Probability: **{intrusion_proba:.4f}**")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            st.info("Check model schema compatibility with the input form fields.")

    if dataset is not None:
        st.write("Available columns from loaded dataset:")
        st.dataframe(pd.DataFrame({"feature": dataset.columns}), use_container_width=True)


def main() -> None:
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Go to",
        [
            "Project Overview",
            "Dataset Overview",
            "EDA Visualizations",
            "Model Performance",
            "Prediction / Demo",
        ],
    )

    dataset, source_label, source_filename = load_active_dataset()
    metrics = load_optional_metrics()

    st.sidebar.markdown("---")
    st.sidebar.caption("AI Intrusion Detection System Portfolio App")
    st.sidebar.caption(source_label)
    if source_filename:
        st.sidebar.caption(f"Active file: `{source_filename}`")

    if page == "Project Overview":
        render_project_overview()
    elif page == "Dataset Overview":
        render_dataset_overview(dataset, source_label)
    elif page == "EDA Visualizations":
        render_eda_section(dataset, source_label)
    elif page == "Model Performance":
        render_model_performance(metrics)
    elif page == "Prediction / Demo":
        render_prediction_demo(dataset)


if __name__ == "__main__":
    main()
