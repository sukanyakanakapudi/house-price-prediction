# ====== app.py ======
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.svm import SVR
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# ====== Load dataset ======
@st.cache_data
def load_data():
    df = pd.read_csv("House Price Prediction Dataset.csv") 
    return df 

df = load_data()

# ====== Select features and target ======
X = df[['Area', 'Bedrooms', 'Bathrooms', 'Floors', 'YearBuilt',
        'Location', 'Condition', 'Garage']]
y = df['Price']

# ====== Preprocessing ======
numeric_cols = ['Area', 'Bedrooms', 'Bathrooms', 'Floors', 'YearBuilt']
categorical_cols = ['Location', 'Condition', 'Garage']

preprocessor = ColumnTransformer(
    transformers=[
        ('cat', OneHotEncoder(drop='first', handle_unknown='ignore'), categorical_cols),
        ('num', StandardScaler(), numeric_cols)
    ]
)

# ====== SVR Pipeline ======
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', SVR(kernel='rbf', C=100, gamma=0.1, epsilon=0.1))
])

# ====== Train model ======
@st.cache_resource
def train_model():
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model.fit(X_train, y_train)
    return model

trained_model = train_model()

# ====== Streamlit UI ======
st.set_page_config(page_title="🏠 House Price Predictor ", layout="centered")

st.markdown("<h1 style='text-align:center; color:#2E86C1;'>🏡 House Price Prediction </h1>", unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>Enter the house details below 👇</p>", unsafe_allow_html=True)
st.markdown("---")

# ====== Input fields ======
col1, col2 = st.columns(2)

with col1:
    area = st.number_input("🏘️ Area (sq ft)", min_value=500, max_value=10000, value=2000)
    bedrooms = st.slider("🛏 Bedrooms", 1, 5, 3)
    bathrooms = st.slider("🛁 Bathrooms", 1, 4, 2)
    floors = st.slider("🏢 Floors", 1, 3, 1)

with col2:
    year = st.slider("📅 Year Built", 1900, 2023, 2005)
    location = st.selectbox("📍 Location", ['Downtown', 'Suburban', 'Urban', 'Rural'])
    condition = st.selectbox("🏗 Condition", ['Excellent', 'Good', 'Fair', 'Poor'])
    garage = st.selectbox("🚗 Garage", ['Yes', 'No'])

st.markdown("<br>", unsafe_allow_html=True)

# ====== Predict button ======
center_col1, center_col2, center_col3 = st.columns([1,1,1])
with center_col2:
    if st.button("🔮 Predict Price", use_container_width=True):
        input_data = pd.DataFrame([{
            'Area': area,
            'Bedrooms': bedrooms,
            'Bathrooms': bathrooms,
            'Floors': floors,
            'YearBuilt': year,
            'Location': location,
            'Condition': condition,
            'Garage': garage
        }])

        prediction = trained_model.predict(input_data)[0]
        st.success(f"💰 **Estimated House Price:** {prediction:,.2f}")

st.markdown("---")
st.markdown("<p style='text-align:center; color:gray;'>streamlit</p>", unsafe_allow_html=True)
