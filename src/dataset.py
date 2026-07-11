import torch
from torch.utils.data import Dataset
import json
import os
import numpy as np

class CosmicDataset(Dataset):
    def __init__(self, data_dir):
        self.data_dir = data_dir
        self.file_list = [f for f in os.listdir(data_dir) if f.endswith('.json')]

    def __len__(self):
        return len(self.file_list)

    def process_auger_json(self, data):
        grid = np.zeros((28, 28))
        stations = data.get('stations', [])
        if not stations: return torch.tensor(grid, dtype=torch.float32).unsqueeze(0)
        
        x_coords = [s['x'] for s in stations]
        y_coords = [s['y'] for s in stations]
    
        min_x, max_x = min(x_coords), max(x_coords)
        min_y, max_y = min(y_coords), max(y_coords)
    
        for s in stations:
            dx = max_x - min_x if max_x != min_x else 1
            dy = max_y - min_y if max_y != min_y else 1
            
            ix = int((s['x'] - min_x) / dx * 27)
            iy = int((s['y'] - min_y) / dy * 27)
        
            grid[ix, iy] = np.log1p(s['signal'])
        
        return torch.tensor(grid, dtype=torch.float32).unsqueeze(0)

    def __getitem__(self, idx):
        file_path = os.path.join(self.data_dir, self.file_list[idx])
        
        with open(file_path, 'r') as f:
            data = json.load(f)
            
            image = self.process_auger_json(data)

            energy = 0.0
            if 'sdrec' in data:
                energy = data['sdrec'].get('energy', 0.0)
            elif 'fdrec' in data and len(data['fdrec']) > 0:
                energy = data['fdrec'][0].get('totalEnergy', 0.0)
                
            label = 1 if energy >= 0.5 else 0
                
        return image, torch.tensor(label, dtype=torch.long)