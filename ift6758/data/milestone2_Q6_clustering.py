# Milestone 2 - Question 6 : Clustering avec K-Means

# K-Means regroupe les tirs qui se ressemblent. La probabilité qu'un tir
# soit un but = le taux de buts de son groupe dans l'ensemble d'entraînement.

from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import wandb
from sklearn.calibration import CalibrationDisplay
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ift6758.data.milestone2_Q5 import load_q5_data

RANDOM_STATE = 42
figures = Path("figures/milestone2")
figures.mkdir(parents=True, exist_ok=True)


def train_kmeans(X_train, y_train, k):
    """Entraîne K-Means et calcule le taux de buts de chaque groupe."""
    model = make_pipeline(
        SimpleImputer(strategy="median"),   # valeurs manquantes -> médiane
        StandardScaler(),                   # même échelle pour toutes les caractéristiques
        KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10),
    )
    groups = model.fit_predict(X_train)
    goal_rates = pd.Series(y_train.to_numpy()).groupby(groups).mean()
    return model, goal_rates


def predict_proba(model, goal_rates, X):
    """Probabilité de but = taux de buts du groupe du tir."""
    return goal_rates.reindex(model.predict(X)).to_numpy()


def main():
    # 1. Données (mêmes que la question 5)
    train, val, features = load_q5_data()
    features = train[features].select_dtypes(include=["number", "bool"]).columns.tolist()  # K-Means : numériques seulement
    X_train, X_val = train[features].astype(float), val[features].astype(float)
    y_train, y_val = train["is_goal"], val["is_goal"]
    print(f"Entraînement : {len(train)} tirs | Validation : {len(val)} tirs | {len(features)} caractéristiques")

    # 2. Choisir le nombre de groupes k
    #    Avec peu de groupes, le modèle ne donne que k probabilités différentes -> on en essaie plusieurs.
    results = []
    for k in [5, 10, 20, 50, 100, 200]:
        model, goal_rates = train_kmeans(X_train, y_train, k)
        auc = roc_auc_score(y_val, predict_proba(model, goal_rates, X_val))
        results.append({"k": k, "auc": auc})
        print(f"k = {k:3d}  ->  AUC validation = {auc:.4f}")
    results = pd.DataFrame(results)
    best_k = int(results.loc[results["auc"].idxmax(), "k"])
    print(f"Meilleur k : {best_k}")

    plt.figure(figsize=(6, 4))
    plt.plot(results["k"], results["auc"], marker="o")
    plt.xlabel("Nombre de groupes k")
    plt.ylabel("AUC (validation)")
    plt.title("Choix du nombre de groupes")
    plt.tight_layout()
    plt.savefig(figures / "q6_kmeans_choix_k.png")
    plt.close()

    # 3. Modèle final
    model, goal_rates = train_kmeans(X_train, y_train, best_k)
    probs = predict_proba(model, goal_rates, X_val)

    auc = roc_auc_score(y_val, probs)
    average_precision = average_precision_score(y_val, probs)
    brier = brier_score_loss(y_val, probs)
    print(f"AUC : {auc:.4f} | Average precision : {average_precision:.4f} | Brier : {brier:.4f}")

    # 4. Les 4 figures demandées
    # 4a. Courbe ROC
    fpr, tpr, _ = roc_curve(y_val, probs)
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"K-Means k={best_k} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Aléatoire")
    plt.xlabel("Taux de faux positifs")
    plt.ylabel("Taux de vrais positifs")
    plt.title("Courbe ROC")
    plt.legend()
    plt.savefig(figures / "q6_kmeans_roc.png")
    plt.close()

    # 4b et 4c. Taux de buts et proportion cumulée de buts selon le centile de probabilité
    df = pd.DataFrame({"is_goal": y_val.to_numpy(), "prob": probs})
    df["centile"] = df["prob"].rank(pct=True) * 100
    df["tranche"] = (np.ceil(df["centile"] / 5) * 5).clip(5, 100)   # tranches de 5 centiles
    by_bin = df.groupby("tranche")["is_goal"].agg(["sum", "mean"]).sort_index(ascending=False)
    by_bin["cumul"] = by_bin["sum"].cumsum() / df["is_goal"].sum()

    plt.figure(figsize=(6, 5))
    plt.plot(by_bin.index, by_bin["mean"] * 100, marker="o")
    plt.gca().invert_xaxis()
    plt.xlabel("Centile de probabilité du modèle")
    plt.ylabel("Taux de buts (%)")
    plt.title("Taux de buts")
    plt.savefig(figures / "q6_kmeans_taux_buts.png")
    plt.close()

    plt.figure(figsize=(6, 5))
    plt.plot(by_bin.index, by_bin["cumul"] * 100)
    plt.gca().invert_xaxis()
    plt.xlabel("Centile de probabilité du modèle")
    plt.ylabel("Proportion cumulée de buts (%)")
    plt.title("Proportion cumulée de buts")
    plt.savefig(figures / "q6_kmeans_buts_cumules.png")
    plt.close()

    # 4d. Courbe de fiabilité
    CalibrationDisplay.from_predictions(y_val, probs, n_bins=10, name=f"K-Means k={best_k}")
    plt.title("Courbe de fiabilité")
    plt.savefig(figures / "q6_kmeans_fiabilite.png")
    plt.close()

    # 5. Sauvegarder le modèle (pipeline + taux de buts par groupe)
    model_path = figures / f"q6_kmeans_k{best_k}.joblib"
    joblib.dump({"model": model, "goal_rates": goal_rates, "features": features}, model_path)

    # 6. WandB : métriques, figures, modèle + registre
    run = wandb.init(
        entity="IFT6758-2026-B07",
        project="milestone2_Question6",
        name=f"q6-kmeans-k{best_k}",
        config={"model": "KMeans", "n_clusters": best_k, "random_state": RANDOM_STATE, "features": features},
        tags=["milestone2_q6", "clustering", "kmeans"],
    )
    run.log({
        "validation_auc": auc,
        "average_precision": average_precision,
        "brier_score": brier,
        "roc": wandb.Image(str(figures / "q6_kmeans_roc.png")),
        "taux_buts": wandb.Image(str(figures / "q6_kmeans_taux_buts.png")),
        "buts_cumules": wandb.Image(str(figures / "q6_kmeans_buts_cumules.png")),
        "fiabilite": wandb.Image(str(figures / "q6_kmeans_fiabilite.png")),
    })
    artifact = wandb.Artifact(f"q6-kmeans-k{best_k}", type="model")
    artifact.add_file(str(model_path))
    run.log_artifact(artifact)
    run.link_artifact(artifact, target_path="wandb-registry-model/xg-models")  # À ADAPTER : registre de l'équipe
    print("Lien WandB :", run.url)
    run.finish()


if __name__ == "__main__":
    main()

# Sources : 
# Pour sk-learn pipeline : https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html
# Pour K-Means : https://scikit-learn.org/stable/modules/generated/sklearn.cluster.KMeans.html
# Pour sk-learn metrics : https://scikit-learn.org/stable/modules/classes.html#module-sklearn.metrics
# Pour CalibrationDisplay, la courbe de fiabilité : https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibrationDisplay.html
# Pour SimpleImputer, remplace les valeurs manquantes par la médiane : https://scikit-learn.org/stable/modules/generated/sklearn.impute.SimpleImputer.html
# Pour StandardScaler, centre et réduit les caractéristiques : https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html
# Pour .cumsum, la proportion cumulée de buts : https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.cumsum.html
# Pour .ceil, , qui découpe en tranches de 5 centiles : https://numpy.org/doc/stable/reference/generated/numpy.ceil.html