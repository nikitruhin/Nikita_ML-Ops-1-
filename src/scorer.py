import pandas as pd
import logging
from catboost import CatBoostClassifier

logger = logging.getLogger(__name__)

model = CatBoostClassifier()
model.load_model('./models/my_catboost.cbm')
THRESHOLD = 0.98

def make_pred(processed_df, file_path):
    proba = model.predict_proba(processed_df)[:, 1]
    pred = (proba > THRESHOLD).astype(int)
    idx = pd.read_csv(file_path).index
    return pd.DataFrame({'index': idx, 'prediction': pred})