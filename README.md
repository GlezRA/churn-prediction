# Ejercicio de predicción de churn en empresa de telecomunicaciones

Este proyecto implementa un sistema de Machine Learning para predecir la fuga de clientes (churn) en una empresa de telecomunicaciones. Incluye desde el preprocesamiento automatizado y el entrenamiento de modelos, hasta una interfaz web interactiva lista para producción.

---

## Estructura del Proyecto

El proyecto sigue una arquitectura modular y limpia:

```text
├── models/               # Pipelines y modelos entrenados (.pkl)
├── notebooks/            
    ├── analisis.py       # Notebook de Jupyter para EDA y análisis
├── src/                  # Código fuente
│   ├── train.py          # Script de entrenamiento, evaluación e
├── app.py                # Interfaz web interactiva (Streamlit)
└── requirements.txt      # Dependencias del proyecto con versiones fijas


## Instalar dependencias:

```bash
pip install -r requirements.txt

## Flujo de trabajo:
 
Para limpiar los datos

```bash
load_and_clean_data('../data/clientes.csv')

Para hacer estratifación y preprocesado

```bash
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
get_preprocessor(X_train)

Para entrenar y evaluar los modelos implementados

```bash
train_and_evaluate(X_train, X_test, y_train, y_test, preprocessor)

Para predecir la posibilidad de churn en un cliente nuevo cuyos datos se pasan como diccionario

```bash
pred, prob = predict_churn(nuevo_cliente)

