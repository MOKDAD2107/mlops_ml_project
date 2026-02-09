import json
from pathlib import Path
import yaml
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix,accuracy_score, f1_score
from sklearn.pipeline import Pipeline

from src.data import load_dataset
from src.features import build_numeric_preprocess
from src.model import build_model

def load_cfg(path="config/train.yaml"):
   return yaml.safe_load(open(path,"r",encoding="utf-8"))

def save_confusion_matrix(y_true,y_pred,outpath:Path):
    cm=confusion_matrix(y_true,y_pred)
    plt.figure(figsize=(5,4))
    plt.imshow(cm)
    plt.title("Confusion Matrix")
    plt.xlabel("Pred")
    plt.ylabel("True ")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j,i,str(cm[i,j]),ha="center",va="center")
    plt.tight_layout()
    plt.savefig(outpath,dpi=200)
    plt.close()
def main():
    cfg=load_cfg()
    art_dir=Path(cfg.get("artifacts_dir","artifacts"))
    art_dir.mkdir(exist_ok=True)
    X,y=load_dataset(cfg)
    X_train,X_test,y_train,y_test=train_test_split(
        X,y,
        test_size=float(cfg["split"].get("test_size")),
        random_state=int(cfg["split"].get("random_state")),
        stratify=y
    )

    preprocess=build_numeric_preprocess()
    model=build_model(cfg)
    pipe=Pipeline(steps=[
        ("preprocess",preprocess),
        ("model",model)
    ])
     
    pipe.fit(X_train,y_train)
    y_pred=pipe.predict(X_test)
    acc=accuracy_score(y_test,y_pred)
    f1=f1_score(y_test,y_pred,average="macro")

    #Artifacts
    joblib.dump(pipe, art_dir/"model.joblib")
    json.dump({"accuracy":acc,"f1_score":f1}, 
              open(art_dir/"metrics.json","w"),
              indent=2)
    save_confusion_matrix(y_test,y_pred,art_dir/"confusion_matrix.png")
    print("Train OK:", {"accuracy":acc,"f1_score":f1})
if __name__=="__main__":
    main()