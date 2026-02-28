import streamlit as st
import pandas as pd
import numpy as np
import joblib
import logging
from PIL import Image
from pathlib import Path

st.set_page_config(
    page_title="Human Activity Recognition",
    page_icon="📱",
    layout="wide"
)

BASE_PATH = Path("F:/processing_projects/machine_learnning/HumanActivation")
LOG_PATH = BASE_PATH / "logs"
LOG_PATH.mkdir(exist_ok=True)

logging.basicConfig(
    filename=LOG_PATH / "app.log",
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)

logger = logging.getLogger("HAR_APP")

@st.cache_resource(show_spinner="Loading models & data...")
def load_artifacts():
    train_features = joblib.load(
        BASE_PATH / "model_features/K12_train_features.joblib"
    )

    model = joblib.load(
        BASE_PATH / "models/K12-tuned-random_forest.joblib"
    )

    encoder = joblib.load(
        BASE_PATH / "models/encoder_weights.joblib"
    )

    real_data = joblib.load(
        BASE_PATH / "model_features/K12_train_dataset.joblib"
    )

    return train_features, model, encoder, real_data


train_features, model, le, real_data = load_artifacts()
N_FEATURES = len(train_features)

logger.info("Artifacts loaded successfully")


st.title("📱 Human Activity Recognition System")
st.caption("Production-ready ML inference system")

mode = st.sidebar.radio(
    "Select Mode",
    ["Batch Prediction", "Real-Time Prediction"]
)

def get_random_sample(data, n_features):
    """
    Safe sampler that works with:
    - NumPy array
    - Pandas DataFrame
    """
    if isinstance(data, np.ndarray):
        idx = np.random.randint(0, data.shape[0])
        sample = data[idx]

    elif isinstance(data, pd.DataFrame):
        sample = (
            data
            .sample(1)
            .iloc[0]
            .values
        )

    else:
        raise TypeError("Unsupported dataset format")

    if sample.shape[0] != n_features:
        raise ValueError(
            f"Invalid feature size: expected {n_features}, got {sample.shape[0]}"
        )

    return sample

if mode == "Batch Prediction":
    st.subheader("📂 Batch Prediction")

    uploaded_file = st.file_uploader(
        "Upload CSV file",
        type=["csv"]
    )

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.dataframe(df.head())

        missing = set(train_features) - set(df.columns)
        if missing:
            st.error(f"Missing features: {missing}")
            st.stop()

        if st.button("Run Prediction"):
            with st.spinner("Predicting..."):
                X = df[train_features].dropna()
                preds = model.predict(X)

                df.loc[X.index, "Predicted Activity"] = (
                    le.inverse_transform(preds)
                )

            logger.info("Batch prediction completed")

            st.success("Prediction completed successfully")

            summary = (
                df["Predicted Activity"]
                .value_counts()
                .to_frame("Samples")
            )

            st.bar_chart(summary)
            st.dataframe(summary)

else:
    st.subheader("⏱ Real-Time Activity Prediction")
    st.info(
        "Demo mode. Real deployment requires real sensor time windows."
    )

    col1, col2 = st.columns([1, 2])

    
    with col1:
        image = Image.open(BASE_PATH / "phone.jpeg")
        st.image(image, use_container_width=True)

        if st.button("Load Real Sample"):
            try:
                sample_values = get_random_sample(
                    real_data, N_FEATURES
                )
                logger.info("Real sample loaded")

            except Exception as e:
                logger.error(str(e))
                st.error(str(e))
                st.stop()
        else:
            sample_values = np.zeros(N_FEATURES)

   
    with col2:
        input_values = [
            st.number_input(
                feature,
                value=float(sample_values[i]),
                format="%.6f"
            )
            for i, feature in enumerate(train_features)
        ]

    
    if st.button("🚀 Predict Activity"):
        input_df = pd.DataFrame(
            [input_values],
            columns=train_features
        )

        with st.spinner("Running inference..."):
            pred = model.predict(input_df)
            probs = model.predict_proba(input_df)[0]

        label = le.inverse_transform(pred)[0]
        confidence = probs.max()

        logger.info(
            f"Prediction: {label} | Confidence: {confidence:.2f}"
        )

        st.success(f"🏃 Predicted Activity: **{label}**")
        st.metric("Confidence", f"{confidence:.2%}")

        prob_df = pd.DataFrame({
            "Activity": le.classes_,
            "Probability": probs
        }).sort_values("Probability", ascending=False)

        st.dataframe(prob_df, use_container_width=True)
