# Milestone 2 - Question 7 : Évaluer sur l'ensemble de test
#
# On récupère les 5 modèles finaux dans le registre WandB (3 régressions logistiques
# de la partie 3, le meilleur XGBoost de la partie 5, le réseau de neurones de la
# partie 6), puis on les évalue sur les tirs 2023/24 mis de côté à la partie 2 :
# saison régulière, puis séries éliminatoires.
# Mêmes quatre figures qu'à la partie 3 avec une figure par type et une courbe par modèle.

# Imports
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # pour « import ift6758 »
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import wandb
from sklearn.metrics import accuracy_score, roc_auc_score
from ift6758.data.milestone2_Q2 import load_test_set
from ift6758.data.milestone2_Q3 import (
    goal_prob, plot_cumulative, plot_goalrate, plot_reliability, plot_roc,
)
from ift6758.data.milestone2_Q4 import load_feature_table


DATA_DIR = Path(__file__).resolve().parent   # dossier ift6758/data, peu importe d'où on lance
CACHE_Q4 = DATA_DIR / "processed" / "previous_events_2023.csv"   # séparé du cache 2016-2022
FIGURES = Path("figures/milestone2")         # même dossier que les fonctions de la Q3
PREDICTIONS = Path("predictions/milestone2")  # CSV des probabilités de but sur le test
ENTITY = "IFT6758-2026-B07"
PROJECT = "milestone2_Question7"

# Le pipeline du réseau de neurones contient clean_transform_data, enregistrée par joblib
# comme « ift6758.data.milestone2_Q6_neural_network.clean_transform_data ». Pour recharger
# le modèle, joblib importe ce fichier, qui importe la Q5, qui exige HOCKEY_DATA_DIR.
os.environ.setdefault("HOCKEY_DATA_DIR", str(DATA_DIR))

# nom affiché -> chemin dans le registre WandB
# Les caractéristiques de chaque modèle sont lues dans le modèle lui-même (feature_names_in_)
MODELS = {
    "LR distance": "wandb-registry-model/q3-logistic-regression:distance",
    "LR angle": "wandb-registry-model/q3-logistic-regression:angle",
    "LR distance + angle": "wandb-registry-model/q3-logistic-regression:distance_angle",
    "XGBoost tuned": "wandb-registry-model/q5-xgboost:all-features-tuned",
    "Neural network": "wandb-registry-model/q6-models:mlp",
}

# Mêmes listes que dans milestone2_Q5.py
numeric_features = [
    "game_seconds", "period", "x", "y", "distance", "angle",
    "last_x", "last_y", "time_since_last", "dist_from_last",
    "rebound", "angle_change", "speed",
    "pp_elapsed", "shooter_skaters_pen", "opponent_skaters_pen",
]
categorical_features = ["shot_type", "last_event_type"]


# Copie de la fonction du réseau de neurones (question 6). Elle sert seulement si le modèle
# a été enregistré en lançant le fichier directement (nom « __main__.clean_transform_data ») :
# elle existe alors sous ce nom dans le script qu'on lance, c'est-à-dire ici.
neg_to_nan = ["time_since_last", "pp_elapsed"]
log_features = ["speed", "time_since_last"]

# Temps négatifs -> NaN, puis log(1 + x) sur les caractéristiques asymétriques.
def clean_transform_data(X):
    X = X.copy()
    for col in neg_to_nan:
        X.loc[X[col] < 0, col] = np.nan
    for col in log_features:
        X[col] = np.log1p(X[col])
    return X

# Même préparation qu'aux parties 3, 5 et 6 : caractéristiques de la Q4, angle absolu,
# lignes sans distance/angle retirées, colonnes 0/1 pour les catégories.
def prepare(shots):
    df = load_feature_table(shots, DATA_DIR, CACHE_Q4)
    df["angle_abs"] = df["angle"].abs()
    n_total = len(df)
    df = df.dropna(subset=["distance", "angle_abs"])
    print(f"{n_total - len(df)} lignes retirées, {len(df)} tirs gardés")

    df = pd.get_dummies(df, columns=categorical_features, dtype=int)
    df[numeric_features] = df[numeric_features].astype(float)
    return df

# Tirs 2023/24 de la saison régulière et des séries.
def load_test_sets():
    return {
        "regular": prepare(load_test_set(DATA_DIR, "Regular season")),
        "playoffs": prepare(load_test_set(DATA_DIR, "Playoffs")),
    }

# Télécharge un modèle du registre WandB et le charge avec joblib.
def load_model(run, registry_path):
    artifact = run.use_artifact(registry_path, type="model")
    folder = Path(artifact.download())
    return joblib.load(next(folder.glob("*.joblib")))

# Probabilité de but avec exactement les colonnes vues à l'entraînement, dans le
# même ordre. Une catégorie absente du test (ex. un type de tir jamais vu) donne 0.
def predict(clf, df):
    features = list(clf.feature_names_in_)
    missing = [f for f in features if f not in df.columns]
    if missing:
        print(f"Colonnes absentes du test, mises à 0 : {missing}")
    return goal_prob(clf, df.reindex(columns=features, fill_value=0), features)

# Probabilités de but, métriques et les quatre figures pour un ensemble de test.
def evaluate(run, models, test_df, prefix):
    y = test_df["is_goal"]
    goal_probs = {}
    scores = []
    for name, clf in models.items():
        goal_probs[name] = predict(clf, test_df)
        accuracy = accuracy_score(y, goal_probs[name] >= 0.5)
        auc = roc_auc_score(y, goal_probs[name])
        scores.append({"model": name, "accuracy": accuracy, "auc": auc})
        print(f"{prefix} | {name} : accuracy = {accuracy:.3f}, AUC = {auc:.3f}")

    print(f"{prefix} | Accuracy (aucun but) : {1 - y.mean():.3f}  "
          f"({len(y)} tirs, {int(y.sum())} buts)")

    # Probabilités de but des 5 modèles : une ligne par tir, une colonne par modèle
    predictions = test_df[["game_id", "event_id", "period", "game_seconds", "is_goal"]].copy()
    for name, p in goal_probs.items():
        predictions[f"prob_{name}"] = p
    csv_path = PREDICTIONS / f"{prefix}_predictions.csv"
    predictions.to_csv(csv_path, index=False)
    print(f"Prédictions enregistrées : {csv_path}")

    plot_roc(y, goal_probs, prefix)
    plot_goalrate(y, goal_probs, prefix)
    plot_cumulative(y, goal_probs, prefix)
    plot_reliability(y, goal_probs, prefix)
    plt.close("all")

    # Métriques et figures dans WandB
    run.log({
        f"{prefix}/scores": wandb.Table(dataframe=pd.DataFrame(scores)),
        f"{prefix}/roc": wandb.Image(str(FIGURES / f"{prefix}_roc.png")),
        f"{prefix}/goal_rate": wandb.Image(str(FIGURES / f"{prefix}_goal_rate.png")),
        f"{prefix}/cumulative_goals": wandb.Image(str(FIGURES / f"{prefix}_cumulative_goals.png")),
        f"{prefix}/reliability": wandb.Image(str(FIGURES / f"{prefix}_reliability.png")),
    })
    for s in scores:
        run.summary[f"{prefix}/{s['model']}/auc"] = s["auc"]
        run.summary[f"{prefix}/{s['model']}/accuracy"] = s["accuracy"]

    # Le CSV aussi dans WandB, pour que toute l'équipe puisse le télécharger
    artifact = wandb.Artifact(f"{prefix}_predictions", type="predictions")
    artifact.add_file(str(csv_path))
    run.log_artifact(artifact)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    PREDICTIONS.mkdir(parents=True, exist_ok=True)
    test_sets = load_test_sets()

    run = wandb.init(entity=ENTITY, project=PROJECT, name="q7-test-evaluation",
                     job_type="evaluation", tags=["milestone2_q7", "test"],
                     config={"models": MODELS, "test_season": "2023-24"})

    models = {name: load_model(run, path) for name, path in MODELS.items()}

    evaluate(run, models, test_sets["regular"], prefix="q7_regular")
    evaluate(run, models, test_sets["playoffs"], prefix="q7_playoffs")

    print("Lien WandB :", run.url)
    run.finish()


if __name__ == "__main__":
    main()

# Sources :
# Télécharger un artefact du registre : https://docs.coreweave.com/products/registry/download_use_artifact
# wandb.Run.use_artifact : https://docs.wandb.ai/models/ref/python/experiments/run
# DataFrame.reindex (mêmes colonnes qu'à l'entraînement) : https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.reindex.html