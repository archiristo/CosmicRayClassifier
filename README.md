# 🌌 Cosmic Vision: Pierre Auger Observatory Data Analysis

![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge&logo=PyTorch&logoColor=white)

![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B.svg?style=for-the-badge&logo=Streamlit&logoColor=white)

This repository bridges **Astroparticle Physics** and **Computer Vision**. It provides an end-to-end deep learning pipeline to classify cosmic ray shower footprints (High vs. Low Energy) using raw JSON data from the [Pierre Auger Observatory](https://opendata.auger.org/).

## ✨ Key Features
*   **Custom CNN Architecture (`CosmicCNN`):** Extracts spatial features from 28x28 detector grid heatmaps.
*   **Meta-Heuristic Optimization:** Implements Particle Swarm Optimization (PSO) to dynamically search and assign the most optimal Learning Rate (LR) before the main training loop.
*   **Automated Data Pipeline:** Flawlessly parses complex JSON dictionaries, distinguishing between Surface Detector (SD) and Fluorescence Detector (FD) records.
*   **Interactive Dashboard:** A pure Python Streamlit web application for real-time inference and spatial data visualization.

## 🧠 Model Performance & Results
After optimizing the learning rate via PSO (Best LR: `0.000760`), the model was trained on a highly imbalanced dataset blending SD750 and SD1500 records. 

*   **Accuracy:** **~99.1%**
*   **Robustness:** The model successfully overcame the class collapse (predicting only the majority class) and confidently identified rare high-energy cosmic showers (True Positives: 206).

## 🛠️ Tech Stack
*   **Deep Learning:** PyTorch, Torchvision
*   **Data Processing:** NumPy, Pandas, JSON
*   **Optimization:** MetAlgo
*   **Visualization & UI:** Streamlit, Matplotlib, Seaborn, Scikit-learn

## 🚀 How to Run the Project

### 1. Installation
Clone the repository and install the required dependencies:

```bash
git clone [https://github.com/archiristo/CosmicVision.git](https://github.com/archiristo/CosmicVision.git)
cd CosmicVision
pip install torch torchvision numpy pandas matplotlib seaborn scikit-learn streamlit MetAlgo
```

### 2. Prepare the Data
Create a datasets/data/mixed_auger_data/ directory and place your .json event files downloaded from the Pierre Auger Open Data portal inside it.

### 3. Train the Model
Run the main pipeline. This will initialize the PSO optimization, train the model, plot the confusion matrix, and save the weights as cosmic_cnn_model.pth.

```bash
python main.py
```

### 4. Launch the Interactive Observatory
To visualize heatmaps and run real-time AI predictions on new cosmic ray events:

```bash
streamlit run app.py
```

Developed by archiristo. Exploring the universe through code.