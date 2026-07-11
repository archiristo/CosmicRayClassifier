import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
import numpy as np
from src.dataset import CosmicDataset
from src.model import CosmicCNN
from src.evaluate import evaluate_model
from metAlgo.algorithms.swarm_and_physics.particle_swarm import ParticleSwarmOptimization as pso
from metAlgo.framework.base_problem import BaseProblem

class LearningRateProblem(BaseProblem):
    def __init__(self, fitness_func, bounds):
        self.fitness_func = fitness_func
        self.bounds = np.array([bounds])
        super().__init__(dim=1, bounds=self.bounds, name="LR_Optimization")

    def evaluate(self, x):
        return self.fitness_func(x[0])

def main():
    print("--- 1. Veri Seti Hazırlanıyor ---")
    full_dataset = CosmicDataset(data_dir="datasets/data/dataSD750/")
    
    train_size = int(0.8 * len(full_dataset))
    test_size = len(full_dataset) - train_size
    train_dataset, test_dataset = random_split(full_dataset, [train_size, test_size])

    train_dataloader = DataLoader(train_dataset, batch_size=1, shuffle=True)
    test_dataloader = DataLoader(test_dataset, batch_size=1, shuffle=False)

    print("--- 2. Model Başlatılıyor ---")
    model = CosmicCNN()

    def fitness_function(lr_value):
        lr = float(lr_value) 
        local_model = CosmicCNN() 
        optimizer = optim.Adam(local_model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()
        
        local_model.train()
        for epoch in range(3): 
            total_loss = 0
            for data, target in train_dataloader:
                optimizer.zero_grad()
                output = local_model(data)
                loss = criterion(output, target.long())
                loss.backward()
                optimizer.step()
                total_loss += loss.item()
            
        return total_loss / len(train_dataloader)

    print("--- 3. PSO ile Hiperparametre Optimizasyonu Başlıyor ---")
    problem = LearningRateProblem(fitness_func=fitness_function, bounds=[0.0001, 0.01])
    particleswarm = pso(problem=problem, pop_size=10, w=0.9, c1=2.0, c2=2.0)

    if hasattr(particleswarm, 'initialize'):
        particleswarm.initialize()
    elif hasattr(particleswarm, 'init'):
        particleswarm.init()

    best_lr = 0.001 
    for i in range(5): 
        best_pos, best_fit = particleswarm.step()
        best_lr = best_pos[0]
        print(f"İterasyon {i}: En iyi LR = {best_lr:.6f}, Loss = {best_fit:.4f}")

    print(f"\n--- 4. ASIL EĞİTİM (En İyi LR: {best_lr:.6f} ile) ---")
    final_optimizer = optim.Adam(model.parameters(), lr=best_lr)
    final_criterion = nn.CrossEntropyLoss()
    
    model.train()
    for epoch in range(15):  
        epoch_loss = 0
        for data, target in train_dataloader:
            final_optimizer.zero_grad()
            output = model(data)
            loss = final_criterion(output, target.long())
            loss.backward()
            final_optimizer.step()
            epoch_loss += loss.item()
        print(f"Eğitim Epoch {epoch+1}/15 - Loss: {epoch_loss/len(train_dataloader):.4f}")

    print("\n--- 5. Sınav Vakti! (Test Aşaması) ---")
    evaluate_model(model, test_dataloader)
    

    torch.save(model.state_dict(), "cosmic_cnn_model.pth")

if __name__ == "__main__":
    main()