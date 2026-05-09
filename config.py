import os
from pathlib import Path

class Config:
    BASE_DIR = Path(__file__).parent
    DATA_PATH = os.path.join(BASE_DIR, "data", "copper_data.csv")
    MODEL_PATH = os.path.join(BASE_DIR, "models")
    RANDOM_STATE = 42
    TEST_SIZE = 0.2
