"""
Milestone 2 - Question 6 : Faites de votre mieux
 
Méthode utilisée : arbre de décision (DecisionTreeClassifier) sur toutes les
caractéristiques de la question 4. La profondeur maximale (max_depth) et la
taille minimale des feuilles (min_samples_leaf) sont choisies par recherche par
grille en validation croisée, avec les mêmes plis par match qu'en question 5.
 
Comparé, sur les quatre figures, au meilleur XGBoost de la question 5.2.
Crée un run Wandb par tentative, enregistre le modèle dans le registre de
modèles et produit les figures dans figures/milestone2.
 
Sources :
- XGBClassifier et ses hyperparamètres (section Scikit-Learn API) :
  https://xgboost.readthedocs.io/en/stable/python/python_api.html#module-xgboost.sklearn
- GroupKFold :
  https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.GroupKFold.html
- Argument groups (GridSearchCV.fit) :
  https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.cross_val_score.html
- AUC (roc_auc_score, scoring="roc_auc") :
  https://scikit-learn.org/stable/modules/model_evaluation.html#string-name-scorers
- Wandb et sauvegarde du modèle :
  https://docs.coreweave.com/products/registry/link_version
  https://scikit-learn.org/stable/model_persistence.html
"""
 
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import wandb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
 
from ift6758.data.milestone2_Q3 import (goal_prob, random_baseline,
                                        plot_cumulative, plot_goalrate,
                                        plot_reliability, plot_roc)
# Mêmes données, mêmes plis et mêmes dossiers que la question 5
from ift6758.data.milestone2_Q5 import (load_q5_data, entity, figures, model,
                                        n_folds, n_estimators)
 
# Expériences Wandb de la question 6
project = "milestone2_Question6_decision_tree"
 
# Meilleurs hyperparamètres trouvés par la recherche par grille de 5.2
# (on réentraîne ce modèle ici pour l'ajouter aux figures de comparaison)
xgb_52_params = {"learning_rate": 0.03, "max_depth": 7}
 
# Méthode : grille de l'arbre de décision, 6 x 3 = 18 combinaisons
# - max_depth : nombre maximal de questions oui/non avant d'arriver à une feuille
#   (plus grand = risque de surapprentissage)
# - min_samples_leaf : nombre minimal de tirs d'entraînement dans chaque feuille.
tree_grid = {
    "max_depth": [4, 6, 8, 10, 15, 20],
    "min_samples_leaf": [50, 200, 1000, 2000, 5000],
}
 
 
def plot_grid_search(search, row, col, file_name, title):
    """
    Heatmap de l'AUC moyenne en validation croisée pour chaque combinaison
    (lignes = hyperparamètre row, colonnes = hyperparamètre col).
    Même figure qu'en 5.2, pour n'importe quels hyperparamètres.
    """
    results = pd.DataFrame(search.cv_results_["params"])
    results["auc"] = search.cv_results_["mean_test_score"]
    score_map = results.pivot(index=row, columns=col, values="auc")
 
    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    image = ax.imshow(score_map.values, cmap="viridis")
    ax.set_xticks(range(len(score_map.columns)), labels=score_map.columns)
    ax.set_yticks(range(len(score_map.index)), labels=score_map.index)
    ax.set(xlabel=col, ylabel=row, title=title)
    # Écrire la valeur dans chaque case
    for r in range(score_map.shape[0]):
        for c in range(score_map.shape[1]):
            ax.text(c, r, f"{score_map.values[r, c]:.3f}",
                    ha="center", va="center", color="white")
    fig.colorbar(image, ax=ax, label="AUC (CV)")
    fig.savefig(figures / file_name)
    plt.close(fig)
 
 
def plot_train_vs_cv(search, row, col, file_name):
    """
    Pour la meilleure valeur de row : AUC d'entraînement et de validation croisée
    selon col. Un grand écart entre les deux pourrait indiquer du surapprentissage.
    """
    results = pd.DataFrame(search.cv_results_["params"])
    results["train"] = search.cv_results_["mean_train_score"]
    results["cv"] = search.cv_results_["mean_test_score"]
    results["cv_std"] = search.cv_results_["std_test_score"]
    best_value = search.best_params_[row]
    subset = results[results[row] == best_value].sort_values(col)
 
    fig, ax = plt.subplots(figsize=(7, 3.5), layout="constrained")
    ax.plot(subset[col], subset["train"], "o-", label="Training")
    ax.errorbar(subset[col], subset["cv"], yerr=subset["cv_std"],
                fmt="o-", capsize=4, label="Cross-validation")
    ax.set(xlabel=col, ylabel="AUC",
           title=f"Training vs cross-validated AUC ({row} = {best_value})")
    ax.legend()
    ax.grid(alpha=0.4)
    fig.savefig(figures / file_name)
    plt.close(fig)
 
 
def xgb_52(train, val, features):
    """
    Réentraîne le meilleur XGBoost de 5.2 (mêmes données et hyperparamètres)
    pour le comparer aux modèles de la question 6. Pas de run Wandb car ce modèle
    est déjà enregistré dans le registry (question 5.2).
    """
    xgb = XGBClassifier(n_estimators=n_estimators, n_jobs=-1, **xgb_52_params)
    xgb.fit(train[features], train["is_goal"])
    return goal_prob(xgb, val, features)
 
 
def q6_decision_tree(train, val, features):
    """
    Méthode : arbre de décision sur toutes les caractéristiques, max_depth et
    min_samples_leaf choisis par recherche par grille en validation croisée sur
    l'entraînement. L'ensemble de validation sert seulement à évaluer le modèle final.
    """
    # L'arbre de scikit-learn n'accepte pas les valeurs manquantes : on les remplace
    # par la médiane de l'entraînement (fillna, comme en 5.3), aussi pour la validation.
    medians = train[features].median()
    X_train = train[features].fillna(medians)
    X_val = val[features].fillna(medians)
 
    run = wandb.init(entity=entity, project=project, name="q6-decision-tree",
                     config={"model": "DecisionTreeClassifier + GridSearchCV",
                             "features": features,
                             "param_grid": tree_grid,
                             "missing_values": "median of training set",
                             "cv": f"GroupKFold({n_folds}) by game_id",
                             "scoring": "roc_auc"},
                     tags=["milestone2_q6", "decision-tree", "tuned", "all-features"])
 
    # - random_state=0 : rend l'arbre reproductible
    # - pas de class_weight="balanced" : il donnerait plus de poids aux buts et
    #   fausserait les probabilités (courbe de fiabilité)
    # - mêmes plis par match (GroupKFold) et même métrique (AUC) qu'en 5.2
    search = GridSearchCV(
        DecisionTreeClassifier(random_state=0),
        tree_grid,
        scoring="roc_auc",
        cv=GroupKFold(n_splits=n_folds),
        return_train_score=True,
    )
    search.fit(X_train, train["is_goal"], groups=train["game_id"])
    best = search.best_estimator_    # déjà réentraîné sur tout l'ensemble d'entraînement
    print("Arbre de décision, meilleurs hyperparamètres :", search.best_params_)
    print(f"Arbre de décision, meilleure AUC en validation croisée : {search.best_score_:.3f}")
 
    # Figures qui justifient le choix des hyperparamètres
    plot_grid_search(search, "min_samples_leaf", "max_depth", "q6_tree_grid_search.png",
                     f"Decision tree: mean cross-validated AUC ({n_folds} folds by game)")
    plot_train_vs_cv(search, "min_samples_leaf", "max_depth", "q6_tree_train_vs_cv.png")
 
    # Évaluation sur l'ensemble de validation
    probs = goal_prob(best, X_val, features)
    auc = roc_auc_score(val["is_goal"], probs)
 
    run.config.update({"best_params": search.best_params_})
    run.log({"cv_auc": search.best_score_, "validation_auc": auc})
 
    # Registre de modèles (même méthode que les questions 3 et 5)
    model_path = model / "decision_tree.joblib"
    joblib.dump(best, model_path)
    artifact = wandb.Artifact("decision_tree", type="model")
    artifact.add_file(str(model_path))
    run.log_artifact(artifact)
    run.link_artifact(artifact, "wandb-registry-model/q6-models", aliases=["decision-tree"])
    run.finish()
    return probs
 
 
def main():
    figures.mkdir(parents=True, exist_ok=True)
    model.mkdir(parents=True, exist_ok=True)
 
    train, val, all_features = load_q5_data()
    y_val = val["is_goal"]
 
    # Une courbe par modèle sur chacune des quatre figures de la question 6
    goal_probs = {}
    goal_probs["XGBoost 5.2 (all features)"] = xgb_52(train, val, all_features)
    goal_probs["Decision tree (all features)"] = q6_decision_tree(train, val, all_features)
    goal_probs["random"] = random_baseline(len(val))
    for name, p in goal_probs.items():
        print(f"{name} AUC: {roc_auc_score(y_val, p):.3f}")
 
    plot_roc(y_val, goal_probs, prefix="q6_tree")
    plot_goalrate(y_val, goal_probs, prefix="q6_tree")
    plot_cumulative(y_val, goal_probs, prefix="q6_tree")
    plot_reliability(y_val, goal_probs, prefix="q6_tree")
 
 
if __name__ == "__main__":
    main()
 