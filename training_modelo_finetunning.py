import pandas as pd
from train import entrenar_modelo_finetune, entrenar_modelo_forget
from models import FourLayerClassifier
from datetime import datetime
import shutil
from joblib import Parallel, delayed
import sys

from utils import ensure_parent_dir       

if __name__ == "__main__":
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    kernels = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 20

    with open('list_gamma.csv', 'r') as f:
        gamma = [float(x) for x in f.read().strip().split(',')]

    def train(r):
        now = datetime.now()
        date = now.strftime("%Y%m%d")
        hour = now.strftime("%H%M%S")
        forget_return = entrenar_modelo_finetune(model_path="models/modelo_base.pth",
                   retain_path="DataSets/retain_set.csv",
                   test_path="DataSets/test_set.csv",
                   forget_path="DataSets/forget_set.csv",
                   epochs=epochs,
                   batch_size=32,
                   lr=0.005,
                   save_path=f"models/modelo_finetunning/modelo_finetunning_r{r}_{date}_{hour}.pth",
                   epoch_save=False)
        
        forget_metrics = forget_return[2]
        df= pd.DataFrame(forget_metrics)
        df.columns = ["FRate", "Utility"]
        path = f'metrics/forget/finetunning/finetunning_metrics_r{r}_{date}_{hour}.csv'
        p = ensure_parent_dir(path)
        df.to_csv(path, index=False)
        
    result = Parallel(n_jobs=kernels)(delayed(train)(r) for r in range(runs))