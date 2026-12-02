"""
Milestone 2 - Question 6 : Faites de votre mieux

Tentative : arbre de décision (DecisionTreeClassifier) sur toutes les
caractéristiques de la question 4. La profondeur maximale (max_depth) et la
taille minimale des feuilles (min_samples_leaf) sont choisies par recherche par
grille en validation croisée, avec les mêmes plis par match qu'en question 5.

Le modèle est enregistré dans le run Wandb (projet milestone2_Question6) et dans
le registre (collection q6-models, alias decision-tree).
 
Sources :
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
import wandb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.tree import DecisionTreeClassifier

from ift6758.data.milestone2_Q3 import (goal_prob, random_baseline,
                                        plot_cumulative, plot_goalrate,
                                        plot_reliability, plot_roc)
# Mêmes données, mêmes plis et mêmes dossiers que la question 5
from ift6758.data.milestone2_Q5 import load_q5_data, entity, figures, model, n_folds

# Projet Wandb question 6
project = "milestone2_Question6"

# Grille de l'arbre de décision, 6 x 5 = 30 combinaisons
# - max_depth : nombre maximal de questions oui/non avant d'arriver à une feuille
#   (plus grand = arbre plus complexe, risque de surapprentissage)
# - min_samples_leaf : nombre minimal de tirs d'entraînement dans chaque feuille.
tree_grid = {
    "max_depth": [4, 6, 8, 10, 15, 20],
    "min_samples_leaf": [50, 200, 1000, 2000, 5000],
}


def q6_decision_tree(train, val, features):
    """
    Arbre de décision sur toutes les caractéristiques, max_depth et min_samples_leaf
    choisis par recherche par grille en validation croisée sur l'entraînement.
    L'ensemble de validation ne sert qu'à évaluer le modèle final.
    """
    # L'arbre de scikit-learn n'accepte pas les valeurs manquantes : on les remplace
    # par la médiane de l'entraînement (fillna, comme en 5.3), aussi pour la validation.
    medians = train[features].median()
    X_train = train[features].fillna(medians)
    X_val = val[features].fillna(medians)
    y_val = val["is_goal"]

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
    )
    search.fit(X_train, train["is_goal"], groups=train["game_id"])
    best = search.best_estimator_    # déjà réentraîné sur tout l'ensemble d'entraînement
    print("Arbre de décision, meilleurs hyperparamètres :", search.best_params_)
    print(f"Arbre de décision, meilleure AUC en validation croisée : {search.best_score_:.3f}")

    # AUC sur l'ensemble de validation
    probs = goal_prob(best, X_val, features)
    auc = roc_auc_score(y_val, probs)
    print(f"Arbre de décision, AUC de validation : {auc:.4f}")

    # Les 4 figures de la partie 3 : arbre de décision et ligne de base aléatoire
    goal_probs = {"Decision tree (all features)": probs,
                  "random": random_baseline(len(val))}
    plot_roc(y_val, goal_probs, prefix="q6_tree")
    plot_goalrate(y_val, goal_probs, prefix="q6_tree")
    plot_cumulative(y_val, goal_probs, prefix="q6_tree")
    plot_reliability(y_val, goal_probs, prefix="q6_tree")

    # Wandb : hyperparamètres choisis et métriques
    run.config.update({"best_params": search.best_params_})
    run.log({"cv_auc": search.best_score_, "validation_auc": auc})

    # Modèle enregistré dans le run, puis dans le registre
    model_path = model / "decision_tree.joblib"
    joblib.dump(best, model_path)
    artifact = wandb.Artifact("decision_tree", type="model")
    artifact.add_file(str(model_path))
    run.log_artifact(artifact)
    run.link_artifact(artifact, "wandb-registry-model/q6-models", aliases=["decision-tree"])
    print("Lien Wandb :", run.url)
    run.finish()


def main():
    figures.mkdir(parents=True, exist_ok=True)
    model.mkdir(parents=True, exist_ok=True)

    train, val, features = load_q5_data()
    q6_decision_tree(train, val, features)


if __name__ == "__main__":
    main()