
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import os

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="InsightHub | Titanic Dashboard",
    page_icon="🚢",
    layout="wide"
)

# ---------------- PATHS ----------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "Models", "best_titanic_model.pkl")
DATA_PATH = os.path.join(BASE_DIR, "Data", "titanic_clean.csv")
CHARTS_DIR = os.path.join(BASE_DIR, "Charts")

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

model = load_model()

# ---------------- TITLE ----------------
st.title("🚢 InsightHub: Titanic Survival Dashboard")
st.markdown("""
Explore Titanic passenger data, understand survival patterns,
and predict the survival outcome of a hypothetical passenger
using a trained Machine Learning model.
""")

st.divider()

# ---------------- DATA ----------------
df = pd.read_csv(DATA_PATH)

# ---------------- OVERVIEW ----------------
st.header("📊 Titanic Dataset Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Passengers", len(df))

with col2:
    st.metric("Survived", int(df["Survived"].sum()))

with col3:
    st.metric("Survival Rate", f'{df["Survived"].mean() * 100:.2f}%')

st.divider()

# ---------------- CHARTS ----------------
st.header("📈 Data Visualizations")

chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    chart_path = os.path.join(CHARTS_DIR, "survival_rate_by_class.png")
    if os.path.exists(chart_path):
        st.image(chart_path, caption="Survival Rate by Passenger Class", width="stretch")
    else:
        st.warning("Survival by class chart not found.")

with chart_col2:
    chart_path = os.path.join(CHARTS_DIR, "passenger_age_distribution.png")
    if os.path.exists(chart_path):
        st.image(chart_path, caption="Passenger Age Distribution", width="stretch")
    else:
        st.warning("Age distribution chart not found.")

st.divider()

# ---------------- PREDICTION ----------------
st.header("🔮 Live Passenger Survival Prediction")
st.write("Enter passenger details below to predict their survival.")

col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox("Passenger Class", [1, 2, 3])
    sex = st.selectbox("Sex", ["Female", "Male"])
    age = st.slider("Age", 1, 80, 25)
    fare = st.slider("Fare (£)", 0.0, 520.0, 32.0)

with col2:
    sibsp = st.selectbox("Siblings / Spouses Aboard", list(range(9)))
    parch = st.selectbox("Parents / Children Aboard", list(range(7)))
    embarked = st.selectbox("Port of Embarkation", ["Southampton", "Cherbourg", "Queenstown"])

# ---------------- FEATURE ENGINEERING ----------------
family_size = sibsp + parch + 1
is_alone = 1 if family_size == 1 else 0

sex_male = 1 if sex == "Male" else 0

embarked_c = 1 if embarked == "Cherbourg" else 0
embarked_q = 1 if embarked == "Queenstown" else 0
embarked_s = 1 if embarked == "Southampton" else 0

input_data = pd.DataFrame([{
    "Pclass": pclass,
    "Sex_male": sex_male,
    "Age": age,
    "Fare": fare,
    "family_size": family_size,
    "is_alone": is_alone,
    "SibSp": sibsp,
    "Parch": parch,
    "Embarked_C": embarked_c,
    "Embarked_Q": embarked_q,
    "Embarked_S": embarked_s
}])

# ---------------- PREDICT ----------------
if st.button("Predict Survival", type="primary"):
    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]

    survived_probability = probabilities[list(model.classes_).index(1)] * 100

    if prediction == 1:
        st.success("🎉 Prediction: This passenger is likely to survive!")
    else:
        st.error("Prediction: This passenger is unlikely to survive.")

    st.metric("Predicted Survival Probability", f"{survived_probability:.2f}%")

    st.progress(int(survived_probability))

    st.subheader("Passenger Input Details")
    st.dataframe(input_data, width="stretch")

st.divider()

# ---------------- MODEL PERFORMANCE ----------------
st.header("🧠 Model Performance")

performance = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall"],
    "Logistic Regression": ["80.45%", "78.33%", "68.12%"],
    "Random Forest": ["78.77%", "79.25%", "60.87%"]
})

st.dataframe(performance, width="stretch")

st.info("""
**Selected Model: Logistic Regression**

Logistic Regression was selected because it achieved higher
test accuracy and recall than Random Forest in our evaluation.
""")

# ---------------- FEATURE IMPORTANCE ----------------
st.header("⭐ Important Features")

importance_path = os.path.join(CHARTS_DIR, "feature_importance.png")

if os.path.exists(importance_path):
    st.image(importance_path, caption="Feature Importance", width="stretch")
else:
    st.warning("Feature importance chart not found.")

st.divider()

st.caption("InsightHub | SkillMe Data Science Internship | Week 4")
