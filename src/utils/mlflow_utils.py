"""
mlflow_utils.py — Utilitaires MLflow pour le projet de tri radiologique.
"""

import mlflow
import mlflow.pytorch
import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc, confusion_matrix
import seaborn as sns
import os


def setup_mlflow(experiment_name: str, tracking_uri: str = "mlruns"):
    """Initialiser MLflow avec un experiment donné."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)
    print(f"✓ MLflow configuré — Experiment : {experiment_name}")
    print(f"  UI : mlflow ui --port 5000 --backend-store-uri {tracking_uri}")


def log_classification_report(y_true, y_pred_proba, labels, threshold=0.5, step=None):
    """Logger les métriques de classification dans MLflow."""
    from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

    y_pred = (y_pred_proba > threshold).astype(int)

    # Métriques globales
    metrics = {
        'f1_micro':        f1_score(y_true, y_pred, average='micro',   zero_division=0),
        'f1_macro':        f1_score(y_true, y_pred, average='macro',   zero_division=0),
        'f1_weighted':     f1_score(y_true, y_pred, average='weighted', zero_division=0),
        'precision_micro': precision_score(y_true, y_pred, average='micro',  zero_division=0),
        'recall_micro':    recall_score(y_true, y_pred, average='micro',     zero_division=0),
    }

    # AUC par classe
    auc_scores = []
    for c in range(y_true.shape[1]):
        if y_true[:, c].sum() > 0:
            score = roc_auc_score(y_true[:, c], y_pred_proba[:, c])
            auc_scores.append(score)
            metrics[f'auc_{labels[c].replace(" ", "_")}'] = score

    metrics['auc_macro'] = np.mean(auc_scores) if auc_scores else 0

    mlflow.log_metrics(metrics, step=step)
    return metrics


def log_roc_curves(y_true, y_pred_proba, labels, artifact_name="roc_curves.png"):
    """Générer et logger les courbes ROC par classe."""
    n_classes = y_true.shape[1]
    ncols = 4
    nrows = (n_classes + ncols - 1) // ncols

    fig, axes = plt.subplots(nrows, ncols, figsize=(4*ncols, 4*nrows))
    axes = axes.flatten()

    for c in range(n_classes):
        ax = axes[c]
        if y_true[:, c].sum() > 0:
            fpr, tpr, _ = roc_curve(y_true[:, c], y_pred_proba[:, c])
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, lw=2, label=f'AUC = {roc_auc:.2f}')
            ax.fill_between(fpr, tpr, alpha=0.2)
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
        ax.set_title(labels[c], fontsize=9)
        ax.set_xlabel('FPR'); ax.set_ylabel('TPR')
        ax.legend(loc='lower right', fontsize=8)

    for c in range(n_classes, len(axes)):
        axes[c].set_visible(False)

    plt.suptitle('Courbes ROC par pathologie', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(artifact_name, dpi=150, bbox_inches='tight')
    mlflow.log_artifact(artifact_name)
    plt.close()
    print(f"✓ Courbes ROC loggées : {artifact_name}")


def log_confusion_matrices(y_true, y_pred_proba, labels, threshold=0.5,
                            artifact_name="confusion_matrices.png"):
    """Logger les matrices de confusion par classe."""
    n_classes = y_true.shape[1]
    y_pred = (y_pred_proba > threshold).astype(int)

    ncols = 4
    nrows = (n_classes + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4*ncols, 3.5*nrows))
    axes = axes.flatten()

    for c in range(n_classes):
        cm = confusion_matrix(y_true[:, c], y_pred[:, c])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    ax=axes[c], cbar=False,
                    xticklabels=['Neg', 'Pos'],
                    yticklabels=['Neg', 'Pos'])
        axes[c].set_title(labels[c], fontsize=9)

    for c in range(n_classes, len(axes)):
        axes[c].set_visible(False)

    plt.suptitle('Matrices de confusion par pathologie', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(artifact_name, dpi=150, bbox_inches='tight')
    mlflow.log_artifact(artifact_name)
    plt.close()
    print(f"✓ Matrices de confusion loggées : {artifact_name}")


def log_training_curves(history: dict, artifact_name="training_curves.png"):
    """Logger les courbes d'entraînement."""
    fig, axes = plt.subplots(1, len(history), figsize=(5*len(history), 4))
    if len(history) == 1:
        axes = [axes]

    for ax, (metric_name, values) in zip(axes, history.items()):
        ax.plot(values, marker='o', markersize=3)
        ax.set_title(metric_name.replace('_', ' ').title())
        ax.set_xlabel('Epoch')
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(artifact_name, dpi=150)
    mlflow.log_artifact(artifact_name)
    plt.close()


def log_model_summary(model, input_shape=(1, 1, 224, 224)):
    """Logger les informations sur le modèle."""
    n_total     = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)

    mlflow.log_params({
        'n_params_total':     n_total,
        'n_params_trainable': n_trainable,
        'n_params_frozen':    n_total - n_trainable,
        'model_class':        model.__class__.__name__
    })

    print(f"Modèle : {model.__class__.__name__}")
    print(f"  Paramètres total     : {n_total:,}")
    print(f"  Paramètres trainable : {n_trainable:,}")
    print(f"  Paramètres gelés     : {n_total - n_trainable:,}")


def get_best_run(experiment_name: str, metric: str = "val_auc_macro"):
    """Récupérer le meilleur run d'un experiment MLflow."""
    client = mlflow.tracking.MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)

    if experiment is None:
        print(f"Experiment '{experiment_name}' non trouvé.")
        return None

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=[f"metrics.{metric} DESC"]
    )

    if not runs:
        print("Aucun run trouvé.")
        return None

    best_run = runs[0]
    print(f"Meilleur run : {best_run.info.run_id}")
    print(f"  {metric} : {best_run.data.metrics.get(metric, 'N/A')}")
    print(f"  Modèle   : {best_run.data.params.get('model_name', 'N/A')}")
    return best_run
