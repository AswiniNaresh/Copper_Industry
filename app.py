import streamlit as st
import pandas as pd
from data_preprocessing import DataPreprocessor
from model_builder import ModelBuilder

def main():
    st.title('Copper Industry Price Prediction')
    
    task = st.selectbox('Select Task', ['Regression', 'Classification'])
    
    # Load preprocessor and model based on task
    preprocessor = DataPreprocessor()
    model = ModelBuilder(model_type=task.lower())
    model.load_model(f'models/{task.lower()}_model.pkl')
    
    # Create input fields for features
    input_data = {}
    
    # Add input fields for each feature
    # (Add specific input fields based on your features)
    
    if st.button('Predict'):
        # Transform input data
        df = pd.DataFrame([input_data])
        df = preprocessor.clean_material_ref(df)
        df = preprocessor.handle_missing_values(df)
        # Add other preprocessing steps
        
        # Make prediction
        prediction = model.predict(df)
        
        # Display result
        if task == 'Regression':
            st.write(f'Predicted Selling Price: {prediction[0]:.2f}')
        else:
            st.write(f'Predicted Status: {"Won" if prediction[0] == 1 else "Lost"}')

if __name__ == '__main__':
    main()