import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

class DataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.label_encoders = {}
        
    def clean_material_ref(self, df):
        """Clean material reference column by converting '00000' to null"""
        df['material_ref'] = df['material_ref'].replace('^00000.*$', None, regex=True)
        return df
        
    def handle_missing_values(self, df):
        """Handle missing values using appropriate methods"""
        numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns
        categorical_cols = df.select_dtypes(include=['object']).columns
        
        # Handle numeric columns
        for col in numeric_cols:
            df[col].fillna(df[col].median(), inplace=True)
            
        # Handle categorical columns
        for col in categorical_cols:
            df[col].fillna(df[col].mode()[0], inplace=True)
            
        return df
        
    def treat_outliers(self, df, columns):
        """Remove outliers using IQR method"""
        for column in columns:
            Q1 = df[column].quantile(0.25)
            Q3 = df[column].quantile(0.75)
            IQR = Q3 - Q1
            df = df[~((df[column] < (Q1 - 1.5 * IQR)) | (df[column] > (Q3 + 1.5 * IQR)))]
        return df
        
    def handle_skewness(self, df, columns):
        """Apply log transformation to handle skewness"""
        for column in columns:
            if df[column].min() > 0:  # Can only log transform positive values
                df[column] = np.log1p(df[column])
        return df
        
    def encode_categorical(self, df, columns):
        """Encode categorical variables"""
        for column in columns:
            if column not in self.label_encoders:
                self.label_encoders[column] = LabelEncoder()
            df[column] = self.label_encoders[column].fit_transform(df[column])
        return df
        
    def scale_features(self, df, columns):
        """Scale numerical features"""
        df[columns] = self.scaler.fit_transform(df[columns])
        return df