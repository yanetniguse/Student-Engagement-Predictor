import streamlit as st
import joblib
import pandas as pd

# Load model
model = joblib.load("student_success_rf_model.pkl")

st.title("Student Success Prediction App")

st.write("Enter student engagement data to predict certification likelihood:")

ndays_act = st.number_input("Days Active", min_value=0)
nevents = st.number_input("Number of Events", min_value=0)
nchapters = st.number_input("Chapters Accessed", min_value=0)
nforum_posts = st.number_input("Forum Posts", min_value=0)
engagement_days = st.number_input("Engagement Duration (days)", min_value=0)

if st.button("Predict"):
    data = pd.DataFrame([[ndays_act, nevents, nchapters, nforum_posts, engagement_days]],
                        columns=["ndays_act", "nevents", "nchapters", "nforum_posts", "engagement_days"])
    prediction = model.predict(data)[0]
    if prediction == 1:
        st.success("✅ Likely to Certify")
    else:
        st.error("⚠️ At Risk of Not Certifying")
