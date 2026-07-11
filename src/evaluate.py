import torch
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

def evaluate_model(model, dataloader):
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for data, target in dataloader:
            output = model(data)
            pred = torch.argmax(output, dim=1)
            all_preds.extend(pred.numpy())
            all_targets.extend(target.numpy())
    
    # Confusion Matrix
    cm = confusion_matrix(all_targets, all_preds)
    
    # Görselleştirme
    plt.figure(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Düşük E', 'Yüksek E'], yticklabels=['Düşük E', 'Yüksek E'])
    plt.xlabel('Tahmin')
    plt.ylabel('Gerçek')
    plt.title('Kozmik Işın Enerji Sınıflandırma Matrisi')
    plt.show()
