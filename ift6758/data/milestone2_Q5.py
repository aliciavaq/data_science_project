"""
Milestone 2 - Question 5 : Modèles avancés (XGBoost)
 
5.1  XGBoost par défaut sur la distance et l'angle (ligne de base XGBoost)
5.2  XGBoost sur toutes les caractéristiques de la question 4, avec une
     recherche par grille des hyperparamètres en validation croisée, puis
     enregistrement du meilleur modèle dans le registre de modèles Wandb
5.3  Sélection de caractéristiques : filtre par corrélation et SelectKBest (k 
     choisi par validation croisée).

Crée les runs Wandb et produit toutes les figures dans figures/milestone2.
 
Sources :
- XGBClassifier et ses hyperparamètres:
  https://xgboost.readthedocs.io/en/stable/python/python_api.html#module-xgboost.sklearn
- GroupKFold :
  https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html
- Argument groups (cross_val_score, GridSearchCV.fit) :
  https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.cross_val_score.html
- AUC (roc_auc_score, scoring="roc_auc") :
  https://scikit-learn.org/stable/modules/model_evaluation.html#string-name-scorers
- Wandb et sauvegarde du modèle :
  https://docs.coreweave.com/products/registry/link_version
  https://scikit-learn.org/stable/model_persistence.html
"""

import os
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import wandb
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_score
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from ift6758.data.milestone2_Q2 import load_dev_set
from ift6758.data.milestone2_Q3 import (train_model, goal_prob, random_baseline,
                                        plot_cumulative, plot_goalrate,
                                        plot_reliability, plot_roc)
from ift6758.data.milestone2_Q4 import load_feature_table

# Dossier des données NHL (variable d'environnement HOCKEY_DATA_DIR)
data = Path(os.environ["HOCKEY_DATA_DIR"])
figures = Path("figures/milestone2")
model = Path("models/milestone2")

# Expériences Wandb
entity = "IFT6758-2026-B07"
project = "milestone2_Question5"

# 5.1 : mêmes caractéristiques que la régression logistique « distance + angle » de Q3
base_features = ["distance", "angle_abs"]

# 5.2 : caractéristiques de la question 4
# Numériques
numeric_features = [
    "game_seconds", "period", "x", "y", "distance", "angle",
    "last_x", "last_y", "time_since_last", "dist_from_last",
    "rebound", "angle_change", "speed",
    "pp_elapsed", "shooter_skaters_pen", "opponent_skaters_pen",
]
# Catégorielles : transformées en colonnes 0/1 (une par catégorie)
categorical_features = ["shot_type", "last_event_type"]

# Grille d'hyperparamètres : 4 profondeurs x 3 taux d'apprentissage = 12 combinaisons
# - max_depth : profondeur maximale de chaque arbre (plus grand = modèle plus complexe)
# - learning_rate : poids de chaque nouvel arbre (plus petit = apprentissage plus prudent)
param_grid = {
    "max_depth": [3, 5, 7, 9],
    "learning_rate": [0.03, 0.1, 0.3],
}
n_estimators = 300   # nombre d'arbres, fixé pour toutes les combinaisons
n_folds = 3          # 12 combinaisons x 3 plis = 36 entraînements, + 1 réentraînement final

# 5.3 : nombres de caractéristiques testés
corr_threshold = 0.8 # stratégie 1 : |r| au-dessus duquel deux caractéristiques sont redondantes
k_values = [3, 5, 8, 12, 16, 18, 20] # stratégie 2 : nombres de caractéristiques testés (+ "all")


def load_q5_data():
    """
    Tirs de la question 2 + caractéristiques de la question 4, prêts pour XGBoost.
    Retourne les ensembles d'entraînement et de validation, et la liste des
    colonnes utilisées par le modèle 5.2.
    """
    shots = load_dev_set(data)   # saisons régulières 2016-17 à 2022-23, colonne "split"
    df = load_feature_table(shots, data, data / "processed" / "previous_events.csv")

    # Mêmes lignes que la question 3 : angle absolu, et on retire les tirs sans distance/angle
    df["angle_abs"] = df["angle"].abs()
    df = df.dropna(subset=["distance", "angle_abs"])

    # Une colonne 0/1 par catégorie (ex. shot_type_wrist). On encode avant de séparer
    # train / val pour que les deux ensembles aient exactement les mêmes colonnes.
    # Un tir sans événement précédent a 0 dans toutes les colonnes last_event_type_*.
    df = pd.get_dummies(df, columns=categorical_features, dtype=int)
    prefixes = tuple(f"{col}_" for col in categorical_features)
    dummy_columns = [col for col in df.columns if col.startswith(prefixes)]

    # XGBoost demande des nombres : booléens (rebound) et entiers nullables (Int64)
    # deviennent des float, et les valeurs manquantes (NA) deviennent NaN
    df[numeric_features] = df[numeric_features].astype(float)

    all_features = numeric_features + dummy_columns
    train = df[df["split"] == "train"]
    val = df[df["split"] == "val"]
    print(f"{len(train)} tirs d'entraînement, {len(val)} tirs de validation, "
          f"{len(all_features)} caractéristiques")
    return train, val, all_features


def q5_1_baseline(train, val):
    """
    5.1 : XGBoost par défaut sur distance + angle (aucun réglage d'hyperparamètres).
    Run Wandb « q5-xgb-distance-angle » ; pas de registre de modèles (énoncé).
    """
    run = wandb.init(entity=entity, project=project, name="q5-xgb-distance-angle",
                     config={"model": "XGBClassifier (default)", "features": base_features},
                     tags=["milestone2_q5", "xgboost", "baseline"])
    xgb = XGBClassifier()          # paramètres par défaut
    xgb.fit(train[base_features], train["is_goal"])
    probs = goal_prob(xgb, val, base_features)
    run.log({"validation_auc": roc_auc_score(val["is_goal"], probs)})
    run.finish()
    return probs


def plot_grid_search(search, file_name):
    """
    Heatmap de l'AUC moyenne en validation croisée pour chaque
    combinaison (lignes = learning_rate, colonnes = max_depth).
    """
    results = pd.DataFrame(search.cv_results_["params"])
    results["auc"] = search.cv_results_["mean_test_score"]
    score_map = results.pivot(index="learning_rate", columns="max_depth", values="auc")

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    image = ax.imshow(score_map.values, cmap="viridis")
    ax.set_xticks(range(len(score_map.columns)), labels=score_map.columns)
    ax.set_yticks(range(len(score_map.index)), labels=score_map.index)
    ax.set(xlabel="max_depth", ylabel="learning_rate",
           title=f"Mean cross-validated AUC ({n_folds} folds by game)")
    # Écrire la valeur dans chaque case
    for row in range(score_map.shape[0]):
        for col in range(score_map.shape[1]):
            ax.text(col, row, f"{score_map.values[row, col]:.3f}",
                    ha="center", va="center", color="white")
    fig.colorbar(image, ax=ax, label="AUC (CV)")
    fig.savefig(figures / file_name)
    plt.close(fig)


def plot_train_vs_cv(search, file_name):
    """
    Pour le meilleur learning_rate : AUC d'entraînement et de validation croisée
    selon max_depth. Un grand écart entre les deux indique du surapprentissage.
    """
    results = pd.DataFrame(search.cv_results_["params"])
    results["train"] = search.cv_results_["mean_train_score"]
    results["cv"] = search.cv_results_["mean_test_score"]
    results["cv_std"] = search.cv_results_["std_test_score"]
    best_rate = search.best_params_["learning_rate"]
    subset = results[results["learning_rate"] == best_rate].sort_values("max_depth")

    fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
    ax.plot(subset["max_depth"], subset["train"], "o-", label="Training")
    ax.errorbar(subset["max_depth"], subset["cv"], yerr=subset["cv_std"],
                fmt="o-", capsize=4, label="Cross-validation")
    ax.set(xlabel="max_depth", ylabel="AUC",
           title=f"Training vs cross-validated AUC (learning_rate = {best_rate})")
    ax.legend()
    ax.grid(alpha=0.4)
    fig.savefig(figures / file_name)
    plt.close(fig)


def q5_2_tuned(train, val, features):
    """
    5.2 : XGBoost sur toutes les caractéristiques, hyperparamètres choisis par
    recherche par grille avec validation croisée sur l'ensemble d'entraînement.
    L'ensemble de validation ne sert qu'à évaluer le modèle final.
    """
    run = wandb.init(entity=entity, project=project, name="q5-xgb-all-features-tuned",
                     config={"model": "XGBClassifier + GridSearchCV",
                             "features": features,
                             "param_grid": param_grid,
                             "n_estimators": n_estimators,
                             "cv": f"GroupKFold({n_folds}) by game_id",
                             "scoring": "roc_auc"},
                     tags=["milestone2_q5", "xgboost", "tuned", "all-features"])

    # - scoring="roc_auc" : on veut bien classer les tirs selon leur probabilité de but
    #   (l'accuracy ne convient pas : ~90 % des tirs ne sont pas des buts, voir Q3)
    # - GroupKFold : tous les tirs d'un même match restent dans le même pli,
    #   comme pour notre division entraînement / validation de la question 2
    # - return_train_score=True : pour comparer entraînement et validation (surapprentissage)
    # - n_jobs=-1 dans XGBoost : utilise tous les coeurs du processeur
    search = GridSearchCV(
        XGBClassifier(n_estimators=n_estimators, n_jobs=-1),
        param_grid,
        scoring="roc_auc",
        cv=GroupKFold(n_splits=n_folds),
        return_train_score=True,
        verbose=2,   # affiche la progression (une ligne par entraînement)
    )
    search.fit(train[features], train["is_goal"], groups=train["game_id"])
    best = search.best_estimator_    # déjà réentraîné sur tout l'ensemble d'entraînement
    print("Meilleurs hyperparamètres :", search.best_params_)
    print(f"Meilleure AUC en validation croisée : {search.best_score_:.3f}")

    # Figures qui justifient le choix des hyperparamètres
    plot_grid_search(search, "q5_2_grid_search.png")
    plot_train_vs_cv(search, "q5_2_train_vs_cv.png")

    # Évaluation sur l'ensemble de validation
    probs = goal_prob(best, val, features)
    auc = roc_auc_score(val["is_goal"], probs)

    run.config.update({"best_params": search.best_params_})
    run.log({"cv_auc": search.best_score_, "validation_auc": auc})

    # Registre de modèles (même méthode que la question 3)
    model_path = model / "xgb_all_features_tuned.joblib"
    joblib.dump(best, model_path)
    artifact = wandb.Artifact("xgb_all_features_tuned", type="model")
    artifact.add_file(str(model_path))
    run.log_artifact(artifact)
    run.link_artifact(artifact, "wandb-registry-model/q5-xgboost", aliases=["all-features-tuned"])
    run.finish()
    # On renvoie aussi le modèle et ses hyperparamètres : 5.3 les réutilise
    return probs, search.best_params_


def plot_correlation(train, file_name):
    """
    Stratégie 1 (filtre) : matrice de corrélation entre les caractéristiques
    numériques et la cible, calculée sur l'entraînement.
    Retourne la matrice pour repérer les caractéristiques redondantes.
    """
    corr = train[numeric_features + ["is_goal"]].corr()

    plt.figure(figsize=(12, 10))
    sns.heatmap(corr, vmin=-1, vmax=1, cmap="coolwarm", annot=True, fmt=".2f", square=True)
    plt.title("Correlation between numeric features and is_goal (training set)")
    plt.tight_layout()
    plt.savefig(figures / file_name)
    plt.close()
    return corr

def redundant_features(corr):
    """
    Une caractéristique est redondante si elle duplique l'information d'une autre. 
    Pour chaque paire avec |r| > corr_threshold, on retire celle des deux qui est 
    la moins corrélée avec la cible is_goal (la moins pertinente).
    """
    target_corr = corr["is_goal"].abs()
    dropped = []
    for i, a in enumerate(numeric_features):
        for b in numeric_features[i + 1:]:
            r = corr.loc[a, b]
            if abs(r) > corr_threshold and a not in dropped and b not in dropped:
                weaker = a if target_corr[a] < target_corr[b] else b
                dropped.append(weaker)
                print(f"{a} / {b} : r = {r:.2f} -> on retire {weaker}")
    if not dropped:
        print(f"Aucune paire avec |r| > {corr_threshold} : aucune caractéristique redondante")
    return dropped


def plot_k_curve(search, file_name):
    """
    Stratégie 2 : AUC en validation croisée selon le nombre k de caractéristiques 
    gardées par SelectKBest.
    """
    results = pd.DataFrame({"k": [str(p["select__k"]) for p in search.cv_results_["params"]],
                            "mean": search.cv_results_["mean_test_score"],
                            "std": search.cv_results_["std_test_score"]})
    fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
    ax.errorbar(results["k"], results["mean"], yerr=results["std"], fmt="o-", capsize=4)
    ax.set(xlabel="Number of features kept by SelectKBest (k)", ylabel="AUC",
           title=f"Cross-validated AUC vs k (best k = {search.best_params_['select__k']})")
    ax.grid(alpha=0.4)
    fig.savefig(figures / file_name)
    plt.close(fig)


def q5_3_feature_selection(train, val, features, best_params):
    """
    5.3 : sélection de caractéristiques avec deux stratégies vues en cours et en démo.
    Les deux réutilisent XGBoost avec les meilleurs hyperparamètres de 5.2 et les
    mêmes plis par match, et sont comparées par l'AUC en validation croisée.

    Stratégie 1 - filtre par corrélation :
        retirer les caractéristiques redondantes (|r| > corr_threshold).
    Stratégie 2 - SelectKBest + GridSearchCV sur k :
        garder les k caractéristiques au meilleur score F (f_classif), k choisi par CV.

    On garde l'ensemble de caractéristiques qui a la meilleure AUC en validation croisée.
    Retourne les probabilités du modèle réduit, ou None si on garde toutes les
    caractéristiques (même modèle qu'en 5.2).
    """
    cv = GroupKFold(n_splits=n_folds)
    groups = train["game_id"]

    # SelectKBest (f_classif) n'accepte pas les valeurs manquantes : pour 5.3, on les
    # remplace par la médiane de l'entraînement (fillna), aussi pour la validation
    medians = train[features].median()
    X_train = train[features].fillna(medians)
    X_val = val[features].fillna(medians)
    y_train = train["is_goal"]

    def new_model():
        # Mêmes hyperparamètres que le meilleur modèle de 5.2
        return XGBClassifier(n_estimators=n_estimators, n_jobs=-1, **best_params)

    # Point de comparaison : toutes les caractéristiques
    scores_all = cross_val_score(new_model(), X_train, y_train, groups=groups,
                                 cv=cv, scoring="roc_auc")
    print(f"Toutes les caractéristiques ({len(features)}) : "
          f"AUC CV = {scores_all.mean():.4f} ± {scores_all.std():.4f}")

    # Stratégie 1 : filtre par corrélation
    corr = plot_correlation(train, "q5_3_correlation.png")
    dropped = redundant_features(corr)
    set_corr = [f for f in features if f not in dropped]
    scores_corr = cross_val_score(new_model(), X_train[set_corr], y_train, groups=groups,
                                  cv=cv, scoring="roc_auc")
    print(f"Stratégie 1, sans redondances ({len(set_corr)}) : "
          f"AUC CV = {scores_corr.mean():.4f} ± {scores_corr.std():.4f}")

    # Stratégie 2 : SelectKBest dans un Pipeline, k choisi par GridSearchCV
    pipeline = Pipeline([
        ("select", SelectKBest(f_classif)),
        ("model", new_model()),
    ])
    k_grid = {"select__k": [k for k in k_values if k < len(features)] + ["all"]}
    search = GridSearchCV(pipeline, k_grid, scoring="roc_auc", cv=cv, verbose=1)
    search.fit(X_train, y_train, groups=groups)
    best_k = search.best_params_["select__k"]
    mask = search.best_estimator_.named_steps["select"].get_support()
    set_kbest = [f for f, keep in zip(features, mask) if keep]
    plot_k_curve(search, "q5_3_auc_vs_k.png")
    print(f"Stratégie 2, SelectKBest (k = {best_k}) : AUC CV = {search.best_score_:.4f}")

    # Choix : l'ensemble avec la meilleure AUC en validation croisée
    candidates = {
        "all features": (features, scores_all.mean()),
        "correlation filter": (set_corr, scores_corr.mean()),
        f"SelectKBest k={best_k}": (set_kbest, search.best_score_),
    }
    chosen_name = max(candidates, key=lambda name: candidates[name][1])
    selected = candidates[chosen_name][0]
    print(f"Ensemble retenu : {chosen_name} ({len(selected)}) -> {selected}")

    run = wandb.init(entity=entity, project=project, name="q5-xgb-feature-selection",
                     config={"model": "XGBClassifier (5.2 hyperparameters)",
                             "best_params": best_params,
                             "missing_values": "median of training set (5.3 only)",
                             "corr_threshold": corr_threshold,
                             "dropped_by_correlation": dropped,
                             "k_values": k_grid["select__k"],
                             "best_k": best_k,
                             "chosen_set": chosen_name,
                             "features": selected},
                     tags=["milestone2_q5", "xgboost", "feature-selection"])
    run.log({"cv_auc_all_features": scores_all.mean(),
             "cv_auc_correlation_filter": scores_corr.mean(),
             "cv_auc_selectkbest": search.best_score_})

    # Un nouveau modèle seulement si l'ensemble choisi diffère de 5.2
    if len(selected) == len(features):
        print("Toutes les caractéristiques sont conservées : même modèle qu'en 5.2.")
        run.finish()
        return None

    reduced = new_model()
    reduced.fit(X_train[selected], y_train)
    probs = goal_prob(reduced, X_val, selected)
    run.log({"validation_auc": roc_auc_score(val["is_goal"], probs)})

    # Registre de modèles, même collection que 5.2 avec un autre alias
    model_path = model / "xgb_selected_features.joblib"
    joblib.dump(reduced, model_path)
    artifact = wandb.Artifact("xgb_selected_features", type="model")
    artifact.add_file(str(model_path))
    run.log_artifact(artifact)
    run.link_artifact(artifact, "wandb-registry-model/q5-xgboost", aliases=["selected-features"])
    run.finish()
    return probs


def main():
    figures.mkdir(parents=True, exist_ok=True)
    model.mkdir(parents=True, exist_ok=True)

    train, val, all_features = load_q5_data()
    y_val = val["is_goal"]

    # Une courbe par modèle sur chacune des quatre figures de la question 5
    goal_probs = {}
    goal_probs["XGBoost (distance, angle)"] = q5_1_baseline(train, val)                       # 5.1
    goal_probs["LogReg (distance, angle)"] = goal_prob(
        train_model(train, base_features), val, base_features)
    probs_52, params_52 = q5_2_tuned(train, val, all_features)                     # 5.2
    goal_probs["XGBoost tuned (all features)"] = probs_52
    probs_53 = q5_3_feature_selection(train, val, all_features, params_52)         # 5.3
    if probs_53 is not None:
        goal_probs["XGBoost tuned (selected features)"] = probs_53
    goal_probs["random"] = random_baseline(len(val))
    for name, p in goal_probs.items():
        print(f"{name} AUC: {roc_auc_score(y_val, p):.3f}")

    plot_roc(y_val, goal_probs, prefix="q5")
    plot_goalrate(y_val, goal_probs, prefix="q5")
    plot_cumulative(y_val, goal_probs, prefix="q5")
    plot_reliability(y_val, goal_probs, prefix="q5")


if __name__ == "__main__":
    main()