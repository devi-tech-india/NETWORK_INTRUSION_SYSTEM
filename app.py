import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------
st.set_page_config(
    page_title="AI-Based Network Intrusion Detection System",
    layout="wide"
)

st.title("🛡️ AI-Based Network Intrusion Detection System")

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("nids.csv")

    # Clean column names
    df.columns = df.columns.str.strip()

    # Check Label column
    if "Label" not in df.columns:
        st.error("❌ Dataset must contain a 'Label' column")
        st.stop()

    # Convert Label to binary
    df["Label"] = df["Label"].astype(str)
    df["Label"] = df["Label"].apply(
        lambda x: 0 if x.upper() == "BENIGN" else 1
    )

    # Remove infinite and NaN values
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True)

    # Split features and label
    y = df["Label"]
    X = df.drop("Label", axis=1)

    # Keep only numeric features
    X = X.select_dtypes(include=[np.number])

    return X, y


X, y = load_data()

st.success("✅ Dataset loaded successfully")
st.write("🔹 Total records:", X.shape[0])
st.write("🔹 Total features:", X.shape[1])

# --------------------------------------------------
# TRAIN TEST SPLIT
# --------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# --------------------------------------------------
# SCALING
# --------------------------------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# --------------------------------------------------
# MODEL TRAINING
# --------------------------------------------------
st.subheader("⚙️ Model Training")

if st.button("🚀 Train Random Forest Model"):
    with st.spinner("Training model..."):
        model = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train_scaled, y_train)

        st.session_state.model = model
        st.session_state.scaler = scaler
        st.session_state.features = X.columns.tolist()

        st.success("✅ Model trained successfully")

# --------------------------------------------------
# MODEL EVALUATION
# --------------------------------------------------
if "model" in st.session_state:
    st.subheader("📊 Model Evaluation")

    model = st.session_state.model
    y_pred = model.predict(X_test_scaled)

    accuracy = accuracy_score(y_test, y_pred)
    st.metric("🎯 Accuracy", f"{accuracy * 100:.2f}%")

    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots()
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")
    st.pyplot(fig)

# --------------------------------------------------
# REAL-TIME PREDICTION
# --------------------------------------------------
st.subheader("🔍 Analyze Network Traffic")

st.info("Enter sample network values to detect intrusion")

flow_duration = st.number_input("Flow Duration", 0.0, 1e7, 1000.0)
fwd_packets = st.number_input("Total Fwd Packets", 0.0, 1e5, 10.0)
packet_length_mean = st.number_input("Packet Length Mean", 0.0, 5000.0, 500.0)
active_mean = st.number_input("Active Mean", 0.0, 1e6, 1000.0)

if st.button("🧠 Analyze Traffic"):
    if "model" not in st.session_state:
        st.warning("⚠️ Please train the model first")
    else:
        # Create empty input
        input_df = pd.DataFrame(
            np.zeros((1, len(st.session_state.features))),
            columns=st.session_state.features
        )

        # Fill known features safely
        feature_map = {
            "Flow Duration": flow_duration,
            "Total Fwd Packets": fwd_packets,
            "Packet Length Mean": packet_length_mean,
            "Active Mean": active_mean
        }

        for col, val in feature_map.items():
            if col in input_df.columns:
                input_df[col] = val

        input_scaled = st.session_state.scaler.transform(input_df)
        prediction = st.session_state.model.predict(input_scaled)

        if prediction[0] == 1:
            st.error("🚨 Intrusion Detected (Malicious Traffic)")
        else:
            st.success("✅ Normal Traffic (Benign)")
