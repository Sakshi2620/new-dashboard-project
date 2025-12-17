import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score,
    recall_score, f1_score, roc_curve, auc
)

# ---------------------- Streamlit Setup ---------------------- #
st.set_page_config(page_title="ML Dashboard", layout="wide")
st.title("ML Dashboard")

sns.set_theme(style="white")

# ---------------------- Sidebar ---------------------- #
st.sidebar.header("📂 Dataset Options")

use_default = st.sidebar.checkbox("Use Iris Dataset")

if use_default:
    iris = load_iris(as_frame=True)
    df = iris.frame
    df["target"] = iris.target
    target_col = "target"
else:
    uploaded_file = st.sidebar.file_uploader("Upload CSV", type=["csv"])
    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        target_col = st.sidebar.selectbox("Select Target Column", df.columns)
    else:
        st.info("Upload a CSV or use the iris dataset.")
        st.stop()

st.subheader("📊 Data Preview")
st.dataframe(df.head())

# ---------------------- Preprocessing ---------------------- #
X = df.drop(columns=[target_col])
y = df[target_col]

# Encode categorical features
for col in X.select_dtypes(include="object"):
    X[col] = LabelEncoder().fit_transform(X[col].astype(str))
if y.dtype == "object":
    y = LabelEncoder().fit_transform(y.astype(str))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ---------------------- Model Selection ---------------------- #
st.sidebar.header("⚙️ Model Selection")
model_choice = st.sidebar.selectbox(
    "Choose Model", ["Random Forest", "KNN", "Decision Tree"]
)

if model_choice == "Random Forest":
    model = RandomForestClassifier(random_state=42)
elif model_choice == "KNN":
    model = KNeighborsClassifier()
else:
    model = DecisionTreeClassifier(random_state=42)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# ---------------------- Metrics ---------------------- #
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

# Show metrics
st.subheader("📈 Performance Metrics")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Accuracy", f"{accuracy:.3f}")
col2.metric("Precision", f"{precision:.3f}")
col3.metric("Recall", f"{recall:.3f}")
col4.metric("F1 Score", f"{f1:.3f}")

# ---------------------- Tabs ---------------------- #
tab1, tab2, tab3 = st.tabs(["📘 Confusion Matrix", "📗 ROC Curve", "📙 Feature Importance"])

# ----- Tab 1: Confusion Matrix ----- #
with tab1:
    st.subheader("🧩 Confusion Matrix")
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    st.pyplot(fig)

# ----- Tab 2: ROC Curve ----- #
with tab2:
    st.subheader("📉 ROC Curve")

    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)

        # Binary ROC
        if len(np.unique(y_test)) == 2:
            fpr, tpr, _ = roc_curve(y_test, y_prob[:, 1])
            roc_auc = auc(fpr, tpr)

            fig, ax = plt.subplots(figsize=(4, 3))
            ax.plot(fpr, tpr, linewidth=2, label=f"AUC = {roc_auc:.3f}")
            ax.plot([0, 1], [0, 1], linestyle="--")  # CORRECT diagonal
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.legend()
            st.pyplot(fig)

        # Multi-class ROC
        else:
            from sklearn.preprocessing import label_binarize
            y_bin = label_binarize(y_test, classes=np.unique(y_test))

            fig, ax = plt.subplots(figsize=(6, 4))
            for i in range(y_bin.shape[1]):
                fpr, tpr, _ = roc_curve(y_bin[:, i], y_prob[:, i])
                roc_auc = auc(fpr, tpr)
                ax.plot(fpr, tpr, linewidth=2, label=f"Class {i} AUC={roc_auc:.3f}")

            ax.plot([0, 1], [0, 1], linestyle="--")  # CORRECT diagonal
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.legend()
            st.pyplot(fig)
    else:
        st.warning("ROC curve not available for this model.")

# ----- Tab 3: Feature Importance ----- #
with tab3:
    st.subheader("🏆 Feature Importance")

    if hasattr(model, "feature_importances_"):
        feature_imp = pd.DataFrame({
            "Feature": X.columns,
            "Importance": model.feature_importances_
        }).sort_values("Importance", ascending=False)

        fig, ax = plt.subplots(figsize=(7, 4))
        sns.barplot(data=feature_imp, x="Importance", y="Feature", palette="viridis", ax=ax)
        st.pyplot(fig)

    else:
        st.info("This model does not provide feature importance.")
