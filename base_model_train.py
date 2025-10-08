from train import entrenar_modelo_base
from models import FourLayerClassifier
from datetime import datetime
import shutil

if __name__ == "__main__":

    results = []
    for run in range(49):
        now = datetime.now()
        date = now.strftime("%Y%m%d")
        hour = now.strftime("%H%M%S")
        path = f"models/modelo_base/modelo_base_{run}_{date}_{hour}.pth"
        accuracy = entrenar_modelo_base(model_class = FourLayerClassifier, 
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
        
        results.append((accuracy, path))

    results.sort(key=lambda x: x[0])

    if len(results) % 2 != 0:
        median_index = len(results) // 2 + 1
    else:
        median_index = len(results) // 2

    median_model = results[median_index]

    model_path = median_model[1]
    model_accuracy = median_model[0]

    shutil.copy(model_path, "models/modelo_base")