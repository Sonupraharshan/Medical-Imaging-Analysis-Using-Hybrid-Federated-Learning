from src.preprocessing.load_wesad import load_wesad
from src.config import RAW_DIR
import numpy as np

X, y = load_wesad(RAW_DIR)
print("Unique labels before mapping:", np.unique(y))
