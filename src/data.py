import pandas as pd
from sklearn.datasets import load_iris
"""
Baseline: iris dataset
Extension: load a dataset from a csv file
"""
def load_dataset(cfg: dict):
   kind=cfg["data"]["kind"]
   if kind=="iris":
      X ,y =load_iris(return_X_y=True, as_frame=True)
      return X,y
   
   #extension : load a dataset from a csv file
   path=cfg["data"]["path"]
   target=cfg["data"]["target"]
   df=pd.read_csv(path)
   y=df[target]
   X=df.drop(columns=[target])
   return X,y
   