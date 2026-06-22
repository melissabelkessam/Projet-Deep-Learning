# Système d'Aide au Tri Radiologique — Deep Learning Project

## Structure du projet
```
chest_xray_project/
├── notebooks/
│   ├── 01_EDA_and_Setup.ipynb          # Analyse exploratoire
│   ├── 02_Supervised_Classification.ipynb  # CNN / ResNet / ViT
│   ├── 03_Anomaly_Detection.ipynb      # AE / VAE
│   └── 04_Multimodal.ipynb             # Image + Texte (OpenI)
├── src/
│   ├── models/
│   │   ├── cnn_scratch.py              # CNN from scratch
│   │   ├── transfer_learning.py        # ResNet / EfficientNet
│   │   ├── vit_model.py                # Vision Transformer
│   │   ├── autoencoder.py              # AE convolutionnel
│   │   ├── vae.py                      # Variational AE
│   │   └── multimodal.py               # Fusion image + texte
│   ├── data/
│   │   ├── chestmnist_loader.py        # Loader ChestMNIST+
│   │   └── openi_loader.py             # Loader OpenI multimodal
│   └── utils/
│       ├── metrics.py                  # AUC, F1, etc.
│       ├── mlflow_utils.py             # Helpers MLflow
│       └── visualization.py           # Courbes, matrices
├── app/
│   └── streamlit_app.py               # Démonstrateur Streamlit
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Lancement du démonstrateur

```bash
streamlit run app/streamlit_app.py
```

## Entraînement (Google Colab recommandé)

Ouvrir les notebooks dans l'ordre :
1. `01_EDA_and_Setup.ipynb`
2. `02_Supervised_Classification.ipynb`
3. `03_Anomaly_Detection.ipynb`
4. `04_Multimodal.ipynb`

## Configuration matérielle

- Recommandé : Google Colab Pro (GPU T4/A100)
- Résolution utilisée : 224×224 (ChestMNIST+)
- Temps d'entraînement estimé par modèle : 30–90 min sur GPU T4

## Seed & reproductibilité

Toutes les expériences utilisent `SEED = 42` (PyTorch, NumPy, random).

## MLflow

```bash
mlflow ui --port 5000
```
