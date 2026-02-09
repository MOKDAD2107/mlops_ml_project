from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

def build_numeric_preprocess():
 """
Prétraitementminimal (baseline):
-imputationmédiane
-standardisation
 """
 return Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])