"""
COLAB_SETUP.py — Coller ce code dans une cellule Colab pour tout configurer.
"""

# ── 1. Cloner le repo ──
# !git clone https://github.com/TON_PSEUDO/chest_xray_project.git
# %cd chest_xray_project

# ── 2. Installer les dépendances ──
# !pip install -r requirements.txt -q

# ── 3. Vérifier le GPU ──
import torch
print("GPU disponible :", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU :", torch.cuda.get_device_name(0))
    print("VRAM :", torch.cuda.get_device_properties(0).total_memory / 1e9, "GB")

# ── 4. Lancer MLflow en background ──
# import subprocess
# subprocess.Popen(['mlflow', 'ui', '--port', '5000'])
# print("MLflow UI lancé sur le port 5000 (utiliser ngrok pour accès externe)")

# ── 5. Ngrok pour accès externe au MLflow UI (optionnel) ──
# !pip install pyngrok -q
# from pyngrok import ngrok
# ngrok.kill()
# ngrok_tunnel = ngrok.connect(5000)
# print("MLflow UI accessible à :", ngrok_tunnel.public_url)

print("✓ Setup Colab prêt. Ouvrir les notebooks dans l'ordre :")
print("  1. notebooks/01_EDA_and_Setup.ipynb")
print("  2. notebooks/02_Supervised_Classification.ipynb")
print("  3. notebooks/03_Anomaly_Detection.ipynb")
print("  4. notebooks/04_Multimodal.ipynb")
