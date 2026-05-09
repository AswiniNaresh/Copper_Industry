from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
import xgboost as xgb
from sklearn.metrics import mean_squared_error, accuracy_score, classification_report
import pickle

class ModelBuilder:
    def __init__(self, model_type='regression'):
        self.model_type = model_type
        self.model = None
        
    def build_model(self):
        """Initialize the appropriate model based on type"""
        if self.model_type == 'regression':
            self.model = RandomForestRegressor(random_state=Config.RANDOM_STATE)
        else:
            self.model = RandomForestClassifier(random_state=Config.RANDOM_STATE)
            
    def train_model(self, X_train, y_train):
        """Train the model"""
        self.model.fit(X_train, y_train)
        
    def evaluate_model(self, X_test, y_test):
        """Evaluate the model"""
        predictions = self.model.predict(X_test)
        if self.model_type == 'regression':
            return mean_squared_error(y_test, predictions, squared=False)
        else:
            return accuracy_score(y_test, predictions)
            
    def save_model(self, path):
        """Save the model to disk"""
        with open(path, 'wb') as f:
            pickle.dump(self.model, f)
            
    def load_model(self, path):
        """Load the model from disk"""
        with open(path, 'rb') as f:
            self.model = pickle.load(f)
