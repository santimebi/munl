from train import entrenar_modelo_base_line
from models import FourLayerClassifier
from datetime import datetime
import shutil
from joblib import Parallel, delayed
import sys       

if __name__ == "__main__":
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    kernels = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 50
    
   
    def train(run):
        now = datetime.now()
        date = now.strftime("%Y%m%d")
        hour = now.strftime("%H%M%S")
        path = f"models/modelo_base_line/modelo_base_line_{run}_{date}_{hour}.pth"
        model, accuracy = entrenar_modelo_base_line(model_class = FourLayerClassifier,
                    train_path="DataSets/retain_set.csv", 
                    test_path="DataSets/test_set.csv", 
                    lr=0.005, 
                    batch_size=32, 
                    epochs=epochs, 
                    summary_flag=False,
                    save_path=path,
                    early_stop=False,
                    patience=50,
                    tolerancia=1e-15)
        
        return (accuracy, path)
    result = Parallel(n_jobs=kernels)(delayed(train)(r) for r in range(runs))

    result.sort(key=lambda x: x[0])

    if len(result) % 2 == 0:
        median_index = len(result) // 2
    elif len(result) == 1:
        median_index = 0
    else:
        median_index = len(result) // 2 + 1

    median_model = result[median_index]

    model_path = median_model[1]
    model_accuracy = median_model[0]

    print(f"Modelo mediana: {model_path} con accuracy {model_accuracy}")

    shutil.copy(model_path, "models/modelo_base_line.pth")