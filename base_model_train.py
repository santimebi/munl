from train import entrenar_modelo_base
from models import FourLayerClassifier
from datetime import datetime
import shutil
from joblib import Parallel, delayed
import os

if __name__ == "__main__":
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    
    # results = []
    # for run in range(2):
    #     now = datetime.now()
    #     date = now.strftime("%Y%m%d")
    #     hour = now.strftime("%H%M%S")
    #     path = f"models/modelo_base/modelo_base_{run}_{date}_{hour}.pth"
    #     model, accuracy = entrenar_modelo_base(model_class = FourLayerClassifier, 
    #                 train_path="DataSets/train_set.csv", 
    #                 test_path="DataSets/test_set.csv", 
    #                 lr=0.005, 
    #                 batch_size=32, 
    #                 epochs=100, 
    #                 summary_flag=False,
    #                 save_path=path,
    #                 early_stop=False,
    #                 patience=50,
    #                 tolerancia=1e-15)
    #     results.append((accuracy, path))
    # results.sort(key=lambda x: x[0])
    
    def train(run):
        now = datetime.now()
        date = now.strftime("%Y%m%d")
        hour = now.strftime("%H%M%S")
        path = f"models/modelo_base/modelo_base_{run}_{date}_{hour}.pth"
        model, accuracy = entrenar_modelo_base(model_class = FourLayerClassifier, 
                    train_path="DataSets/train_set.csv", 
                    test_path="DataSets/test_set.csv", 
                    lr=0.005, 
                    batch_size=32, 
                    epochs=100, 
                    summary_flag=False,
                    save_path=path,
                    early_stop=False,
                    patience=50,
                    tolerancia=1e-15)
        
        return (accuracy, path)
    runs = 9
    result = Parallel(n_jobs=2)(delayed(train)(r) for r in range(runs))
    print(type(result[0][0]))

    result.sort(key=lambda x: x[0])
    print("Después de ordenar:", result)    

    if len(result) % 2 != 0:
        median_index = len(result) // 2 + 1
        print("Impar")
    else:
        median_index = len(result) // 2
        print("Par")
    print(median_index)
    median_model = result[median_index]

    model_path = median_model[1]
    model_accuracy = median_model[0]

    print(f"Modelo mediano: {model_path} con accuracy {model_accuracy}")

    shutil.copy(model_path, "models/modelo_base.pth")