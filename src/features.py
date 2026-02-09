from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import FunctionTransformer

def _clip(X):
    return X.clip(-3,3)

def build_numeric_preprocess():
 """
Prétraitementminimal (baseline):
-imputationmédiane
-standardisation
 """
 return Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("clip", FunctionTransformer(_clip)), 

])