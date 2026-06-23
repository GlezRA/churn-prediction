import streamlit as st
import joblib
import pandas as pd

st.title("📊 Calculadora de riesgo de churn")
st.write("Introduce los datos del cliente para evaluar la probabilidad de abandono.")

# Cargar el modelo
model = joblib.load('models/logreg_pipeline.pkl')

with st.form("churn_form"):
    col1, col2, col3 = st.columns(3)
    
    with col1:
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", [0, 1])
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        
    with col2:
        tenure = st.slider("Tenure ", 0, 72, 12)
        phone = st.selectbox("Phone Service", ["Yes", "No"])
        mult_lines = st.selectbox("Multiple Lines", ["Yes", "No", "No phone service"])
        internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        
    with col3:
        security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
        backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
        protection = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
        tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])

    st.divider() # Línea divisoria visual
    
    col4, col5, col6 = st.columns(3)
    with col4:
        streaming_tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
    with col5:
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
    with col6:
        payment = st.selectbox("Payment Method", ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
        monthly_charges = st.number_input("Monthly Charges", 0.0, 200.0, 50.0)
        total_charges = st.number_input("Total Charges", 0.0, 9000.0, 500.0)

    submitted = st.form_submit_button("Predecir Probabilidad")

if submitted:
    input_data = pd.DataFrame({
        'gender': [gender], 'SeniorCitizen': [senior], 'Partner': [partner],
        'Dependents': [dependents], 'tenure': [tenure], 'PhoneService': [phone],
        'MultipleLines': [mult_lines], 'InternetService': [internet], 'OnlineSecurity': [security],
        'OnlineBackup': [backup], 'DeviceProtection': [protection], 'TechSupport': [tech_support],
        'StreamingTV': [streaming_tv], 'StreamingMovies': [streaming_movies], 'Contract': [contract],
        'PaperlessBilling': [paperless], 'PaymentMethod': [payment],
        'MonthlyCharges': [monthly_charges], 'TotalCharges': [total_charges]
    })
    
    prob = model.predict_proba(input_data)[0][1]
    
    st.metric(label="Probabilidad de churn", value=f"{prob:.2%}")
    if prob > 0.5:
        st.error("⚠️ El cliente tiene alto riesgo de abandono.")
    else:
        st.success("✅ El cliente es estable.")