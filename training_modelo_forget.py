import pandas as pd
from train import entrenar_modelo_forget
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

    def train(g, r):
        now = datetime.now()
        date = now.strftime("%Y%m%d")
        hour = now.strftime("%H%M%S")
        forget_return = entrenar_modelo_forget(model_path="models/modelo_base.pth",
                                                retain_path="DataSets/retain_set.csv",
                                                test_path="DataSets/test_set.csv",
                                                forget_path="DataSets/forget_set.csv",
                                                layer_i=1,
                                                c=1.0,
                                                v_gamma = g,
                                                epochs=epochs,
                                                batch_size=32,
                                                lr=0.005,
                                                save_path=f"models/modelo_forget/modelo_forget_g{g}_r{r}_{date}_{hour}.pth",
                                                summary_flag=False)
        
        forget_metrics = forget_return[2]
        df= pd.DataFrame(forget_metrics)
        df.columns = ["FRate", "Utility"]
        path = f'metrics/forget/forget_metrics_g{g}_r{r}_{date}_{hour}.csv'
        p = ensure_parent_dir(path)
        df.to_csv(path, index=False)
        
    for g in gamma:
        result = Parallel(n_jobs=kernels)(delayed(train)(g, r) for r in range(runs))