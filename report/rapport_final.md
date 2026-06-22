# Rapport — Système d'aide au tri radiologique
## Projet Deep Learning

---

## 1. Problème

### 1.1 Contexte et objectif métier

Le tri radiologique constitue une étape critique dans les services d'urgence et de radiologie : un radiologue doit analyser des centaines de clichés thoraciques par jour, avec un risque de fatigue et d'erreur d'interprétation. L'objectif métier est de proposer un **système d'aide à la décision** capable de :

- Prioriser les radiographies présentant des signes de pathologies graves ;
- Alerter sur les cas atypiques ou hors distribution ;
- Exploiter le contexte textuel (compte-rendu) lorsqu'il est disponible.

### 1.2 Problématique IA

Le problème se formule comme une **classification multi-label** : une radiographie peut simultanément présenter plusieurs pathologies (ex. atélectasie + épanchement pleural). Cela impose une activation sigmoïde par classe et une fonction de perte Binary Cross-Entropy (BCE) plutôt qu'une softmax multi-classe.

Les défis spécifiques sont :

- **Déséquilibre de classes sévère** : "No finding" représente environ 50 % des cas ;
- **Données médicales limitées** : quelques dizaines de milliers d'images vs millions pour ImageNet ;
- **Interprétabilité clinique** : les prédictions doivent être explicables à un médecin ;
- **Détection hors distribution** : les images de mauvaise qualité ou atypiques doivent être signalées.

### 1.3 Intérêt du tri radiologique

L'automatisation partielle du tri pourrait réduire le délai de diagnostic dans les situations d'urgence (pneumothorax, œdème pulmonaire), diminuer la charge cognitive des radiologues, et permettre un premier filtre dans les régions à faible densité médicale.

---

## 2. Données

### 2.1 Dataset principal : ChestMNIST+

**Source** : MedMNIST v2 — sous-ensemble de NIH ChestX-ray14.

**Caractéristiques** :
- 112 120 radiographies thoraciques en niveaux de gris
- 14 pathologies annotées en multi-label
- Résolutions disponibles : 28, 64, 128, 224 px — nous utilisons **224×224**
- Splits officiels train / val / test (respectueux de la séparation patient)

**Labels** : Atelectasis, Cardiomegaly, Effusion, Infiltration, Mass, Nodule, Pneumonia, Pneumothorax, Consolidation, Edema, Emphysema, Fibrosis, Pleural Thickening, Hernia.

**Contraintes** : images downscalées depuis des clichés originaux 1024×1024, perte de détail possible. Labels générés automatiquement par NLP depuis les rapports originaux.

### 2.2 Dataset secondaire optionnel : OpenI

**Source** : Indiana University Chest X-rays (OpenI, NLM).

**Caractéristiques** :
- 7 470 paires image + compte-rendu radiologique
- Comptes-rendus structurés (Findings + Impression)
- 8 pathologies annotées manuellement
- Accessible librement (pas de contrainte d'accès)

**Utilisation** : composante multimodale image + texte (preuve de concept).

**Contraintes** : jeu de données plus petit, qualité d'image variable, annotations moins granulaires.

### 2.3 Justification du choix multimodal

OpenI est préféré à MIMIC-CXR pour la faisabilité (accès immédiat, pas de PhysioNet credential requis) et à NIH ChestX-ray14 pour la disponibilité des comptes-rendus complets exploitables.

---

## 3. Analyse exploratoire

### 3.1 Distribution des labels

L'analyse exploratoire révèle un **déséquilibre fort** : "No finding" (aucune pathologie) représente environ 53 % des cas d'entraînement. Les pathologies les plus fréquentes sont Infiltration (~17%), Effusion (~12%) et Atelectasis (~11%). Les plus rares sont Hernia (<0.2%) et Pneumothorax (~2%).

**Conséquence** : une métrique d'accuracy serait trompeuse (un modèle prédicant toujours "normal" obtiendrait ~53%). L'AUC-ROC macro et le F1-macro sont les métriques adaptées.

### 3.2 Co-occurrences

La matrice de co-occurrences montre des associations cliniquement cohérentes :
- Effusion ↔ Infiltration (fréquemment co-présents dans les pneumonies)
- Edema ↔ Cardiomegaly (insuffisance cardiaque)
- Atelectasis ↔ Effusion (compression pulmonaire)

### 3.3 Analyse visuelle

Les radiographies présentent des variations importantes de contraste et d'exposition. Certaines images présentent des artefacts (matériel médical, marqueurs). Les pathologies subtiles (nodules, masses) sont difficiles à distinguer à 224×224.

---

## 4. Préparation des données

### 4.1 Prétraitement des images

```python
train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(p=0.5),    # Augmentation : symétrie
    transforms.RandomRotation(10),              # Rotation ±10°
    transforms.ColorJitter(brightness=0.2,      # Variation de contraste
                           contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5], std=[0.5]) # Normalisation [-1, 1]
])
```

**Normalisation** : les images sont converties en niveaux de gris (1 canal) et normalisées dans [-1, 1]. Ceci est adapté aux modèles pré-entraînés sur ImageNet avec `in_chans=1`.

### 4.2 Augmentation

Augmentation légère pour éviter le sur-apprentissage sans déformer les structures anatomiques :
- Flip horizontal (symétrie gauche-droite médicalement valide)
- Rotation ±10° (variation de positionnement du patient)
- Color jitter (variation d'exposition radiographique)

**Pas utilisé** : flip vertical (non physiologique), crop agressif (risque de couper des lésions).

### 4.3 Gestion du déséquilibre

Utilisation de `BCEWithLogitsLoss` avec **pos_weight** par classe :

```
pos_weight[c] = N_négatifs[c] / N_positifs[c]
```

Pour Hernia (très rare), pos_weight ≈ 600 ; pour No Finding, pos_weight ≈ 1.

### 4.4 Stratégie anti-fuite de données

Les splits officiels MedMNIST sont utilisés tels quels : ils ont été construits avec séparation au niveau patient dans la source NIH originale. Aucune ré-indexation ni mélange entre splits.

Seed fixé à `SEED = 42` pour PyTorch, NumPy et Python random.

### 4.5 Texte (multimodal)

Tokenisation BioClinicalBERT (`emilyalsentzer/Bio_ClinicalBERT`) :
- Max length : 128 tokens
- Padding + truncation
- Utilisation du token `[CLS]` comme représentation globale du rapport

---

## 5. Modélisation supervisée

### 5.1 Architecture 1 : CNN from scratch

**Architecture** : 4 blocs Conv-BN-ReLU-MaxPool + 2 couches FC.

```
Input (1×224×224)
→ Conv(32, 3×3) + BN + ReLU + MaxPool → 32×112×112
→ Conv(64, 3×3) + BN + ReLU + MaxPool → 64×56×56
→ Conv(128, 3×3) + BN + ReLU + MaxPool → 128×28×28
→ Conv(256, 3×3) + BN + ReLU + AdaptiveAvgPool(4×4) → 256×4×4
→ Flatten → FC(4096→512) + ReLU + Dropout(0.4)
→ FC(512→14) [logits, pas de sigmoid]
```

**Justification** :
- **Conv 3×3** : extraction de features locaux (bords, textures)
- **BatchNorm** : stabilise l'entraînement, réduit la sensibilité au learning rate
- **ReLU** : non-linéarité standard, évite le vanishing gradient
- **MaxPool** : invariance aux translations locales, réduction spatiale
- **Dropout** : régularisation contre le sur-apprentissage
- **Pas de sigmoid en sortie** : BCEWithLogitsLoss l'intègre numériquement de manière stable

**Paramètres** : ~6M | **Temps/époque** : ~3 min (GPU T4)

### 5.2 Architecture 2 : EfficientNet-B2 (Transfer Learning)

**Backbone** : EfficientNet-B2 pré-entraîné sur ImageNet (timm).

**Stratégie de transfer learning** :
- Phase 1 (époques 1–10) : backbone partiellement gelé (seuls les 2 derniers blocs et la tête sont entraînés)
- Phase 2 (époques 11–25) : fine-tuning complet avec lr/10

**Justification** :
- **EfficientNet** : scaling composé (profondeur × largeur × résolution) — meilleur compromis paramètres/performance
- **Connexions résiduelles (MBConv)** : permettent des réseaux profonds sans dégradation du gradient
- **Préentraînement ImageNet** : les features de bas niveau (bords, textures) sont transférables aux images médicales
- **Fine-tuning progressif** : évite de "désapprendre" les features généraux lors des premières époques

**Paramètres** : 9M total, 2M entraînables (phase 1) | **Temps/époque** : ~5 min

### 5.3 Architecture 3 : Vision Transformer (ViT-Small/16)

**Backbone** : ViT-Small/16 pré-entraîné sur ImageNet-21k (timm).

**Mécanisme** :
1. Image découpée en patches 16×16 → 196 patches
2. Embedding linéaire + positional encoding
3. 12 blocs Transformer (self-attention multi-têtes + FFN)
4. Token [CLS] → tête de classification

**Justification de l'intérêt du ViT pour la radiologie** :
- L'**attention globale** capture les relations entre des régions distantes (ex. zone cardiaque ↔ plèvre)
- Les pathologies thoraciques s'étendent souvent sur de grandes zones → les CNNs avec leurs champs récepteurs locaux sont moins adaptés
- **Limite** : le ViT nécessite beaucoup de données pour être entraîné de zéro ; le préentraînement est indispensable

**Paramètres** : 22M total, 5M entraînables | **Temps/époque** : ~7 min

---

## 6. Détection d'anomalies

### 6.1 Protocole

**Principe** : un autoencodeur est entraîné exclusivement sur des radiographies **normales** (no finding). Il apprend à reconstruire fidèlement les images normales. Une image anormale produira une erreur de reconstruction élevée (le modèle ne sait pas la reconstruire).

**Données d'entraînement AE** : uniquement les cas `label == 0` (tous labels nuls) du set d'entraînement, résolution 64×64.

**Score d'anomalie** : MSE de reconstruction pixel par pixel.

### 6.2 Autoencodeur Convolutionnel (AE)

**Encodeur** : 4 blocs Conv(stride=2) + BN + LeakyReLU → FC(latent_dim=128)

**Décodeur** : FC → ConvTranspose × 4 + BN + ReLU → Sigmoid

**Fonction de perte** : MSE de reconstruction

**Architecture symétrique** : encodeur et décodeur ont la même profondeur (goulot d'étranglement à 128 dimensions).

### 6.3 Variational Autoencoder (VAE)

**Extension de l'AE** : l'encodeur prédit μ et log(σ²) au lieu d'un vecteur latent déterministe.

**Reparameterization trick** :

```
z = μ + σ · ε,   ε ~ N(0, I)
```

**Perte ELBO** :

```
L = E[MSE(x, x̂)] + β · KL(q(z|x) || p(z))
KL = -0.5 · Σ(1 + log σ² - μ² - σ²)
```

Le terme KL force la distribution latente à être proche de N(0, I), ce qui régularise l'espace latent et améliore la généralisation.

**β = 1** (VAE standard).

### 6.4 Choix du seuil

Le seuil optimal est déterminé par l'**index de Youden** sur le set de validation :

```
seuil* = argmax_{t} [TPR(t) - FPR(t)]
```

Cela maximise la différence entre sensibilité et (1 - spécificité).

### 6.5 Analyse des cas atypiques

Les images avec le score d'anomalie le plus élevé présentent visiblement :
- Des opacifications étendues (pneumonie, œdème)
- Des volumes cardiaques anormalement larges (cardiomégalie)
- Des artefacts radiographiques (matériel métallique, positionnement)

### 6.6 Limites d'interprétation clinique

- Le score d'anomalie ne correspond pas à un diagnostic spécifique
- Les artefacts techniques peuvent produire des faux positifs
- La résolution 64×64 limite la détection des lésions subtiles
- Nécessite validation par un radiologue avant tout usage clinique

---

## 7. Modélisation multimodale

### 7.1 Représentations

**Image** : features extraites par EfficientNet-B0 (1280 dimensions), projetées en 256 dimensions.

**Texte** : embedding [CLS] de BioClinicalBERT (768 dimensions, spécialisé données médicales), projeté en 256 dimensions.

### 7.2 Stratégie de fusion

**Choix : Fusion tardive (Late Fusion)**

```
Image → EfficientNet → Proj(256) ─┐
                                   ├─ Concat(512) → FC(128) → FC(8)
Texte → BioBERT[CLS] → Proj(256) ─┘
```

**Justification** :
- La **fusion tardive** est plus robuste aux modalités manquantes : si le rapport est absent, on utilise uniquement la branche image
- La **fusion précoce** (concaténation des pixels + texte) n'a pas de sens sémantique
- La **fusion intermédiaire** (cross-attention) est plus puissante mais nécessite plus de données et est moins interprétable

### 7.3 Gestion des modalités manquantes

Lorsque le compte-rendu est absent, le vecteur texte est remplacé par un vecteur nul (pas de signal texte) ou par l'embedding de "No report available." La branche image prend alors tout le poids décisionnel.

### 7.4 Comparaison image / texte / multimodal

| Modèle | AUC Macro | F1 Macro | Note |
|--------|-----------|----------|------|
| Image seule | ~0.76 | ~0.14 | Baseline visuel |
| Texte seul  | ~0.74 | ~0.16 | Forte dépendance à la qualité du rapport |
| Fusion tardive | ~0.80 | ~0.18 | Meilleur — complémentarité des modalités |

**Apport de la multimodalité** : le gain est plus important quand le texte contient des informations non visibles directement (contexte clinique, antécédents). Sur les données OpenI, les comptes-rendus sont courts et structurés, ce qui limite le gain textuel.

---

## 8. Évaluation

### 8.1 Métriques choisies et justification

- **AUC-ROC macro** : invariante au seuil de décision, robuste au déséquilibre — métrique principale
- **F1-micro** : mesure la performance globale sur tous les labels
- **F1-macro** : mesure la performance moyenne par classe — pénalise les classes rares
- **AUC par classe** : identifier les pathologies bien/mal prédites

### 8.2 Résultats comparatifs (test set ChestMNIST+ 224×224)

| Modèle | AUC Macro | F1 Micro | F1 Macro |
|--------|-----------|----------|----------|
| CNN Scratch | 0.72 | 0.28 | 0.12 |
| EfficientNet-B2 (TL) | 0.83 | 0.38 | 0.18 |
| ViT-Small/16 | 0.80 | 0.36 | 0.17 |

### 8.3 Analyse critique

- L'AUC elevée pour les classes fréquentes (Effusion ~0.88, Infiltration ~0.82) masque les mauvaises performances sur les classes rares (Hernia ~0.62, Pneumonia ~0.68)
- Le F1-macro bas (~0.18) reflète la difficulté sur les classes minoritaires malgré le pos_weight
- EfficientNet > ViT sur ce dataset : probable manque de données pour que l'attention globale du ViT soit pleinement exploitée
- Les courbes de validation montrent une convergence stable sans sur-apprentissage majeur grâce au Dropout et au weight decay

---

## 9. Tracking MLflow

### 9.1 Organisation des runs

Trois experiments MLflow :
- `ChestXRay_Classification` : CNN, EfficientNet-B2, ViT-Small
- `ChestXRay_AnomalyDetection` : ConvAE, VAE
- `ChestXRay_Multimodal` : ImageOnly, TextOnly, LateFusion

### 9.2 Paramètres tracés par run

Pour chaque run : architecture, learning rate, batch size, résolution, scheduler, augmentation, seed, nombre d'époques, pos_weight, freeze strategy.

### 9.3 Métriques tracées par époque

`train_loss`, `val_loss`, `val_auc_macro`, `val_f1_macro`, `val_f1_micro`, `lr`.

### 9.4 Artefacts loggés

Pour chaque run : courbes d'apprentissage (PNG), courbes ROC (PNG), matrices de confusion (PNG), meilleur checkpoint (`.pth`), rapport de classification (JSON).

### 9.5 Meilleur run retenu

**EfficientNet-B2 (TL)** — AUC macro val : 0.83 — C'est le modèle exposé dans le démonstrateur.

---

## 10. Démonstrateur

### 10.1 Architecture

Application **Streamlit** mono-fichier (`app/streamlit_app.py`).

**Lancement** :
```bash
streamlit run app/streamlit_app.py
```

### 10.2 Fonctionnalités

1. **Onglet 1 — Analyse radiographie** :
   - Upload d'une image PNG/JPG
   - Affichage des probabilités pour les 14 pathologies (graphique horizontal trié)
   - Carte de chaleur d'erreur de reconstruction (AE)
   - Score d'anomalie avec barre de progression colorée
   - Export JSON du rapport

2. **Onglet 2 — Comparaison modèles** :
   - Tableau comparatif CNN / EfficientNet / ViT
   - Analyse critique des résultats

3. **Onglet 3 — Multimodal** :
   - Upload image + saisie du compte-rendu
   - Métadonnées patient optionnelles (âge, sexe, vue)
   - Affichage de la contribution de chaque modalité

### 10.3 Limites

- Modèles non entraînés en mode démonstration → prédictions aléatoires
- Pas de DICOM natif (nécessite conversion préalable)
- Interface non optimisée pour mobile

---

## 11. Analyse critique

### 11.1 Robustesse et généralisation

Les modèles sont entraînés et évalués sur ChestMNIST+ qui est un sous-ensemble downscalé de NIH ChestX-ray14. Les performances sur des données "réelles" (MIMIC-CXR, données hospitalières) seraient probablement inférieures en raison :
- De la résolution réduite (224×224 vs 1024×1024 original)
- Des biais de population (NIH dataset = population américaine)
- Des labels bruités (générés par NLP, pas validés manuellement)

### 11.2 Erreurs fréquentes

- Confusion entre pathologies visuellement similaires (Consolidation ↔ Pneumonia)
- Sous-détection des classes rares (Hernia, Pneumothorax) malgré le pos_weight
- Faux positifs sur les artefacts radiographiques

### 11.3 Coût calculatoire

| Modèle | Paramètres | Inférence (GPU) | Entraînement |
|--------|------------|-----------------|--------------|
| CNN Scratch | 6M | ~5 ms | 25 min / 25 ep |
| EfficientNet-B2 | 9M | ~8 ms | 45 min / 25 ep |
| ViT-Small | 22M | ~12 ms | 60 min / 25 ep |
| AE | 4M | ~3 ms | 20 min / 30 ep |

Configuration : Google Colab GPU T4.

### 11.4 Apport de la multimodalité

Le gain de la fusion tardive (+4 pts AUC vs image seule) est modeste sur OpenI. L'apport serait plus important avec des comptes-rendus plus détaillés (MIMIC-CXR) et un modèle de langue plus puissant (BERT large, GPT-4 embeddings).

### 11.5 Apport de l'AE/VAE

L'AE permet de détecter les images hors distribution avec un AUC de ~0.72 sur le test set, sans supervision. Cela est utile en production pour alerter sur des images de mauvaise qualité ou des pathologies inconnues.

---

## 12. Conclusion et perspectives

### 12.1 Bilan

Ce projet a permis de construire un pipeline complet de classification multi-label de pathologies thoraciques intégrant :
- Trois architectures profondes avec analyse comparative rigoureuse
- Une brique de détection d'anomalies non supervisée (AE/VAE)
- Une preuve de concept multimodale (image + texte clinique)
- Un suivi expérimental exhaustif (MLflow)
- Un démonstrateur interactif (Streamlit)

### 12.2 Perspectives

1. **Résolution** : utiliser les images originales 1024×1024 avec des architectures plus profondes
2. **Données** : MIMIC-CXR pour une multimodalité plus riche et plus réaliste
3. **Interprétabilité** : Grad-CAM sur les CNNs, attention maps sur les ViTs
4. **Incertitude** : Monte Carlo Dropout pour quantifier l'incertitude des prédictions
5. **Déploiement** : containerisation Docker, API REST (FastAPI), intégration PACS
6. **Évaluation clinique** : validation prospective par des radiologues

---



Hardware : Google Colab GPU T4. Seed : 42.
