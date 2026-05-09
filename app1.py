import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_squared_error, r2_score, accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import pickle
import streamlit as st

# Define feature columns for regression and classification
regression_feature_columns = [
    "item_date", "quantity tons", "customer", "country", "item type",
    "application", "thickness", "width", "material_ref", "product_ref",
    "delivery date"
]

classification_feature_columns = [
    "item_date", "quantity tons", "customer", "country", "item type",
    "application", "thickness", "width", "material_ref", "product_ref",
    "delivery date", "selling_price"  # Include selling_price for classification
]


# Step 1: Load Dataset
def load_data(filepath):
    data = pd.read_csv("sample_dataset.csv")
    return data

# Step 2: Data Preprocessing
def preprocess_data(df, task):
    df['Material_Reference'] = df['Material_Reference'].replace('00000', np.nan)
    df = df[df['Status'].isin(['WON', 'LOST'])] if task == 'classification' else df

    # Handle missing values
    imputer_num = SimpleImputer(strategy='mean')
    imputer_cat = SimpleImputer(strategy='most_frequent')
    
    num_cols = df.select_dtypes(include=['float64', 'int64']).columns
    cat_cols = df.select_dtypes(include=['object']).columns

    df[num_cols] = imputer_num.fit_transform(df[num_cols])
    df[cat_cols] = imputer_cat.fit_transform(df[cat_cols])

    # Encode categorical variables
    for col in cat_cols:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])

    # Handle skewness
    skewed_cols = df[num_cols].apply(lambda x: x.skew()).sort_values(ascending=False)
    for col in skewed_cols.index:
        if abs(skewed_cols[col]) > 0.5:
            df[col] = np.log1p(df[col])

    return df

# Step 3: Train Regression Model
def train_regression_model(df):
    X = df.drop(columns=['Selling_Price'])
    y = df['Selling_Price']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestRegressor(random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("Regression Metrics:")
    print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred))}")
    print(f"R2 Score: {r2_score(y_test, y_pred)}")

    return model

# Step 4: Train Classification Model
def train_classification_model(df):
    X = df.drop(columns=['Status'])
    y = df['Status']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print("Classification Metrics:")
    print(classification_report(y_test, y_pred))

    return model

# Step 5: Save Models
def save_model(model, filename):
    with open(filename, 'wb') as f:
        pickle.dump(model, f)

# Step 6: Load Models
def load_model(filename):
    with open(filename, 'rb') as f:
        model = pickle.load(f)
    return model

# Step 7: Streamlit App
def main():
    st.title("Copper Industry Prediction App")

    task = st.sidebar.selectbox("Select Task", ["Regression", "Classification"])
    
    if task == "Regression":
        st.subheader("Predict Selling Price")
        features = {}
        for col in regression_feature_columns:
            if col == "item_date" or col == "delivery date":
                features[col] = st.date_input(f"Enter {col}")
            else:
                features[col] = st.text_input(f"Enter {col}")
        
        if st.button("Predict Selling Price"):
            model = load_model('regression_model.pkl')
            df = pd.DataFrame([features])
            prediction = model.predict(df)
            st.success(f"Predicted Selling Price: {prediction[0]}")

    elif task == "Classification":
        st.subheader("Predict Lead Status")
        features = {}
        for col in classification_feature_columns:
            if col == "item_date" or col == "delivery date":
                features[col] = st.date_input(f"Enter {col}")
            else:
                features[col] = st.text_input(f"Enter {col}")
        
        if st.button("Predict Status"):
            model = load_model('classification_model.pkl')
            df = pd.DataFrame([features])
            prediction = model.predict(df)
            status = 'WON' if prediction[0] == 1 else 'LOST'
            st.success(f"Predicted Status: {status}")

if __name__ == "__main__":
    main()
