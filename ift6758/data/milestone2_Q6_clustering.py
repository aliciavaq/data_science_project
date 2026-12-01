# Milestone 2 - Question 6 : Clustering avec K-Means
#
# K-Means regroupe les tirs qui se ressemblent. La probabilité qu'un tir soit un but
# = le taux de buts de son groupe dans l'ensemble d'entraînement.
# k est choisi par validation croisée par match (comme à la Q5 et pour le MLP) ;
# l'ensemble de validation sert seulement à évaluer le modèle final.

# Imports
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))   # pour « import ift6758 »
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import wandb
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from ift6758.data.milestone2_Q3 import (plot_cumulative, plot_goalrate, plot_reliability,
                                        plot_roc, random_baseline)
from ift6758.data.milestone2_Q5 import load_q5_data

RANDOM_STATE = 42
K_VALUES = [5, 10, 20, 50, 100, 200]          # nombres de groupes testés
N_FOLDS = 3                                   # mêmes plis par match qu'à la Q5
LOG_FEATURES = ["speed", "time_since_last"]   # très asymétriques : log(1 + x)

ENTITY = "IFT6758-2026-B07"
PROJECT = "milestone2_Question6"
figures = Path("figures/milestone2")
models = Path("models/milestone2")


def train_kmeans(X, y, k):
    """Entraîne K-Means et calcule le taux de buts de chaque groupe."""
    log_step = ColumnTransformer(
        [("log", FunctionTransformer(np.log1p), LOG_FEATURES)],
        remainder="passthrough",                 # les autres colonnes passent telles quelles
    )
    model = make_pipeline(
        log_step,                                # log(1 + x) sur les colonnes asymétriques
        SimpleImputer(strategy="median"),        # valeurs manquantes -> médiane
        StandardScaler(),                        # même échelle pour toutes les caractéristiques
        KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=3),
    )
    groups = model.fit_predict(X)
    goal_rates = pd.Series(y.to_numpy()).groupby(groups).mean()
    return model, goal_rates


def predict_proba(model, goal_rates, X):
    """Probabilité de but = taux de buts du groupe du tir."""
    return goal_rates.reindex(model.predict(X)).to_numpy()


def cv_auc(X, y, game_ids, k):
    """AUC moyenne en validation croisée ; tous les tirs d'un match restent dans le même pli."""
    scores = []
    for tr, te in GroupKFold(n_splits=N_FOLDS).split(X, y, game_ids):
        model, goal_rates = train_kmeans(X.iloc[tr], y.iloc[tr], k)
        scores.append(roc_auc_score(y.iloc[te], predict_proba(model, goal_rates, X.iloc[te])))
    return np.mean(scores), np.std(scores)


def main():
    figures.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)

    # 1. Données (mêmes que la question 5 ; catégories déjà en colonnes 0/1)
    train, val, features = load_q5_data()
    X_train, X_val = train[features], val[features]
    y_train, y_val = train["is_goal"], val["is_goal"]
    print(f"Entraînement : {len(train)} tirs | Validation : {len(val)} tirs | "
          f"{len(features)} caractéristiques")

    # 2. Choisir k par validation croisée sur l'entraînement
    #    Avec peu de groupes, le modèle ne donne que k probabilités différentes -> on en essaie plusieurs.
    results = []
    for k in K_VALUES:
        mean, std = cv_auc(X_train, y_train, train["game_id"], k)
        results.append({"k": k, "auc": mean, "std": std})
        print(f"k = {k:3d}  ->  AUC CV = {mean:.4f} ± {std:.4f}")
    results = pd.DataFrame(results)
    best_k = int(results.loc[results["auc"].idxmax(), "k"])
    print(f"Meilleur k : {best_k}")

    fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
    ax.errorbar(results["k"], results["auc"], yerr=results["std"], fmt="o-", capsize=4)
    ax.set_xscale("log")
    ax.set_xticks(K_VALUES, labels=K_VALUES)
    ax.set(xlabel="Number of clusters k", ylabel="AUC",
           title=f"Cross-validated AUC vs k ({N_FOLDS} folds by game, best k = {best_k})")
    ax.grid(alpha=0.4)
    fig.savefig(figures / "q6_kmeans_choice_k.png")
    plt.close(fig)

    # 3. Modèle final : entraîné sur tout l'entraînement, évalué sur la validation
    model, goal_rates = train_kmeans(X_train, y_train, best_k)
    probs = predict_proba(model, goal_rates, X_val)

    auc = roc_auc_score(y_val, probs)
    average_precision = average_precision_score(y_val, probs)
    brier = brier_score_loss(y_val, probs)
    print(f"Validation -> AUC : {auc:.4f} | Average precision : {average_precision:.4f} | "
          f"Brier : {brier:.4f}")

    # 4. Les 4 figures, avec les mêmes fonctions que la question 3
    goal_probs = {f"K-Means (k={best_k})": probs, "random": random_baseline(len(val))}
    plot_roc(y_val, goal_probs, prefix="q6_kmeans")
    plot_goalrate(y_val, goal_probs, prefix="q6_kmeans")
    plot_cumulative(y_val, goal_probs, prefix="q6_kmeans")
    plot_reliability(y_val, goal_probs, prefix="q6_kmeans")
    plt.close("all")

    # 5. Sauvegarder le modèle (pipeline + taux de buts par groupe + colonnes utilisées)
    model_path = models / f"kmeans_k{best_k}.joblib"
    joblib.dump({"model": model, "goal_rates": goal_rates, "features": features}, model_path)

    # 6. WandB : métriques, figures, modèle + registre
    run = wandb.init(
        entity=ENTITY, project=PROJECT, name=f"q6-kmeans-k{best_k}",
        config={"model": "KMeans", "n_clusters": best_k, "k_values": K_VALUES,
                "cv": f"GroupKFold({N_FOLDS}) by game_id", "random_state": RANDOM_STATE,
                "log_features": LOG_FEATURES, "features": features},
        tags=["milestone2_q6", "clustering", "kmeans"],
    )
    run.log({
        "cv_auc": results["auc"].max(),
        "validation_auc": auc,
        "average_precision": average_precision,
        "brier_score": brier,
        "k_choice": wandb.Table(dataframe=results),
        "choice_k": wandb.Image(str(figures / "q6_kmeans_choice_k.png")),
        "roc": wandb.Image(str(figures / "q6_kmeans_roc.png")),
        "goal_rate": wandb.Image(str(figures / "q6_kmeans_goal_rate.png")),
        "cumulative_goals": wandb.Image(str(figures / "q6_kmeans_cumulative_goals.png")),
        "reliability": wandb.Image(str(figures / "q6_kmeans_reliability.png")),
    })
    artifact = wandb.Artifact(f"kmeans_k{best_k}", type="model")
    artifact.add_file(str(model_path))
    run.log_artifact(artifact)
    run.link_artifact(artifact, "wandb-registry-model/q6-models", aliases=["kmeans"])
    print("Lien WandB :", run.url)
    run.finish()


if __name__ == "__main__":
    main()

# Sources :
# Pour KMeans : https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html
# Pour GroupKFold : https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html
# Pour ColumnTransformer : https://scikit-learn.org/stable/modules/generated/sklearn.compose.ColumnTransformer.html
# Pour FunctionTransformer : https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.FunctionTransformer.html 
# Pour sk-learn pipeline : https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html
# Pour sk-learn metrics : https://scikit-learn.org/stable/modules/classes.html#module-sklearn.metrics
# Pour CalibrationDisplay, la courbe de fiabilité : https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibrationDisplay.html
# Pour SimpleImputer, remplace les valeurs manquantes par la médiane : https://scikit-learn.org/stable/modules/generated/sklearn.impute.SimpleImputer.html
# Pour StandardScaler, centre et réduit les caractéristiques : https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html
# Pour .cumsum, la proportion cumulée de buts : https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.cumsum.html
# Pour .ceil, , qui découpe en tranches de 5 centiles : https://numpy.org/doc/stable/reference/generated/numpy.ceil.html