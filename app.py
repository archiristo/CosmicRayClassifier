import streamlit as st
import torch
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from src.model import CosmicCNN 
st.set_page_config(page_title="Cosmic Ray Observatory", page_icon="🌌", layout="wide")

st.title("Cosmic Ray Observatory: AI-Assisted Analysis")
st.markdown("Upload the raw `.json` data from the Pierre Auger Observatory, and let our CosmicCNN model instantly predict whether the shower is high-energy or low-energy!")

@st.cache_resource
def load_model():
    model = CosmicCNN()
    # Haritayı doğrudan CPU'ya zorlayarak güvenli yükleme yapıyoruz
    model.load_state_dict(torch.load("cosmic_cnn_model.pth", map_location=torch.device('cpu'), weights_only=True))
    model.eval()
    return model

model = load_model()

def process_json_data(data):
    grid = np.zeros((28, 28))
    stations = data.get('stations', [])
    if not stations: return grid
    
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
    return grid

uploaded_file = st.file_uploader("Drag and drop a Pierre Auger JSON file.", type="json")

if uploaded_file is not None:
    data = json.load(uploaded_file)
    grid = process_json_data(data)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Surface Detector Heat Map")
        fig, ax = plt.subplots(figsize=(6, 5))
        sns.heatmap(grid, cmap="magma", ax=ax, cbar=False)
        plt.axis("off")
        st.pyplot(fig)
        
    with col2:
        st.subheader("AI Analysis")
        
        input_tensor = torch.tensor(grid, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        with torch.no_grad():
            output = model(input_tensor)
            st.write(f"🔍 **Modelin Ham Çıktısı (Logits):** {output.numpy()}") # BUNU EKLE
            prediction = torch.argmax(output, dim=1).item()
            confidence = torch.nn.functional.softmax(output, dim=1)[0][prediction].item() * 100
        
        if prediction == 1:
            st.success(f"Decision: High-Energy")
            st.progress(confidence / 100, text=f"Confidence: %{confidence:.2f}")
        else:
            st.info(f"Decision: Low-Energy")
            st.progress(confidence / 100, text=f"Confidence: %{confidence:.2f}")
            
        st.markdown("Statistics")
        energy = 0.0
        if 'sdrec' in data:
            energy = data['sdrec'].get('energy', 0.0)
        elif 'fdrec' in data and len(data['fdrec']) > 0:
            energy = data['fdrec'][0].get('totalEnergy', 0.0)
        
        actual_label = "High" if energy >= 0.5 else "Low"
        st.write(f"Energy Measured by the Detector: {energy:.4f} EeV")
        st.write(f"Label: {actual_label} Energy")