import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import joblib
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

# Fijar semilla para reproducibilidad
RANDOM_STATE = 200

def load_and_clean_data(filepath):
    """Carga los datos y realiza limpiezas básicas."""
    df = pd.read_csv(filepath)
    
    # Rellenamos los espacios en blanco en TotalCharges con NaN y luego convertimos a 0
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'] = df['TotalCharges'].fillna(0)
    
    # Eliminamos customerID porque no aporta valor predictivo
    if 'customerID' in df.columns:
        df = df.drop('customerID', axis=1)
        
    return df

def perform_eda(df, output_dir="../plots"):
    """Genera 2 visualizaciones clave para entender el problema."""
    os.makedirs(output_dir, exist_ok=True)
    
    # Distribución de la variable objetivo
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x='Churn', palette='Set2')
    plt.title('Distribución de la variable objetivo (churn)')
    plt.savefig(f"{output_dir}/target_distribution.png")
    plt.close()
    
    # tenure vs churn
    plt.figure(figsize=(8, 5))
    sns.kdeplot(data=df, x='tenure', hue='Churn', fill=True, common_norm=False, palette='Set1')
    plt.title('Distribución de tenure segmentado por churn')
    plt.savefig(f"{output_dir}/tenure_vs_churn.png")
    plt.close()

def get_preprocessor(X):
    """Crea el transformador de columnas (preprocesamiento)."""
    # Separar variables por tipo, dejamos fuera de las númerica a SeniorCitizen porque es binaria y la trataremos como categórica
    numeric_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
    categorical_features = [col for col in X.columns if col not in numeric_features]

    # Transformador para variables numéricas (imputación + escalado)
    numeric_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

     # Transformador para variables categóricas (imputación + One Hot Encoding)
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', drop='if_binary'))
    ])

    # Devolvemos el preprocesador ensamblado
    return ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ]
    )

def train_and_evaluate(X_train, X_test, y_train, y_test, preprocessor):
    """
    Entrena el Baseline, LogReg y RandomForest, los guarda y retorna las métricas.
    """
    models = {
        "Baseline": DummyClassifier(strategy='most_frequent'),
        "LogReg": LogisticRegression(class_weight='balanced', max_iter=1000),
        "RandomForest": RandomForestClassifier(class_weight='balanced', n_estimators=300, random_state=RANDOM_STATE)
    }
    
    os.makedirs('../models', exist_ok=True)
    results = []
    
    for name, model in models.items():
        pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('classifier', model)])
        pipeline.fit(X_train, y_train)
        
        y_pred = pipeline.predict(X_test)
        
        # Calcular métricas
        metrics = {
            "Modelo": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, zero_division=0),
            "Recall": recall_score(y_test, y_pred, zero_division=0),
            "F1-Score": f1_score(y_test, y_pred, zero_division=0),
            "ROC-AUC": 0.0 
        }
        
        # ROC-AUC solo si el modelo soporta probabilidades
        if hasattr(model, "predict_proba"):
            y_proba = pipeline.predict_proba(X_test)[:, 1]
            metrics["ROC-AUC"] = roc_auc_score(y_test, y_proba)
        else:
            metrics["ROC-AUC"] = 0.0 # El Dummy no tiene predict_proba
            
        results.append(metrics)
        
        # Guardar si no es Baseline
        if name != "Baseline":
            joblib.dump(pipeline, f'../models/{name.lower()}_pipeline.pkl')
            
    return pd.DataFrame(results)

def predict_churn(new_data_dict):
    """
    Carga el modelo LogReg entrenado y predice el riesgo de churn.
    """
    # Cargamos el modelo entrenado
    model = joblib.load('../models/logreg_pipeline.pkl')
    
    # Convertimos el diccionario de entrada a DataFrame
    df_input = pd.DataFrame([new_data_dict])
    
    # Predecimos
    prediction = model.predict(df_input)
    probability = model.predict_proba(df_input)[:, 1]
    
    return prediction[0], probability[0]