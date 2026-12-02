import joblib
import numpy as np
import wandb
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from ift6758.data.milestone2_Q3 import *
from ift6758.data.milestone2_Q5 import load_q5_data, entity, model,figures


# A small number of shots have a negative time_since_last or pp_elapsed. This is an ordering issue of the NHL data itself
# we replace them with NaN
# ***issue was later fixed in Q4 itself. We keep code just in case
neg_to_nan = ["time_since_last", "pp_elapsed"]

# Analysed the distribution of the numeric features and applied log(1 + x)
# to the right-skewed ones.
log_features = ["speed","time_since_last"]


def clean_transform_data(X):
    """
    Sets negative time values to NaN  and aplies log(1 + x) on  skewed features. NaN unchanged.
    """
    X = X.copy()
    for col in neg_to_nan:
        X.loc[X[col] < 0, col] = np.nan
    for col in log_features:
        X[col] = np.log1p(X[col])
    return X


def make_pipeline(hidden=(32,), alpha=1e-4, max_iter=30):
    """
    We set up the pipeline for our neural network following lecture 7:
    -Clean + log.
    -Imputing : MLP does not accept Nan.We  replace the NaN with median feature value 
    -Scaling : We need to standardize all feature values (mean 0, standard deviation 1)
      Otherwise large values dominate and small values/booleans contribute less
    -Neural network: MLPClassifier without early stopping(imbalanced classes.accuracy not best metric).
     Use AUC later( to be confirmed)
     """
    return Pipeline([
        ("clean_log", FunctionTransformer(clean_transform_data)),
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("mlp", MLPClassifier(
            hidden_layer_sizes=hidden,
            alpha=alpha,
            early_stopping=False,   
            max_iter=max_iter,     
            batch_size=512,
            random_state=0,
        )),
    ])



def main():
    train, val, features = load_q5_data()

    #  cross-validation (AUC) settings , same folds by game as Q5
    grid = {"mlp__hidden_layer_sizes": [(16,),(32,),(16, 8),(32,8),(64, 32)],
        "mlp__alpha": [1e-3, 1e-2,],
        "mlp__max_iter": [10, 30, 60,120],
    }

    run = wandb.init(entity=entity, project="milestone2_Question6", name="q6-mlp",
                     config={"model": "MLPClassifier", "grid": str(grid), "batch_size":512,
                             "neg_to_nan": neg_to_nan, "log_features": log_features,
                             "features": features},
                     tags=["milestone2_q6", "neural network"])

    search = GridSearchCV(make_pipeline(), grid, scoring="roc_auc",return_train_score=True,
                          cv=GroupKFold(n_splits=3), n_jobs=-1, verbose=1)
    #rows with same gameid in same fold
    search.fit(train[features], train["is_goal"], groups=train["game_id"])
    best = search.best_estimator_
    print("Best parameters:", search.best_params_)
    print(f"CV AUC: {search.best_score_:.4f}")

    # Evaluation on the validation set
    probs = goal_prob(best, val, features)
    auc = roc_auc_score(val["is_goal"], probs)
    print(f"Validation AUC: {auc:.4f}")
    run.log({"cv_auc": search.best_score_, "validation_auc": auc,
             "best_params": str(search.best_params_)})

   

    # figures
    goal_probs = {"Neural network": probs, "random": random_baseline(len(val))}
    plot_roc(val["is_goal"], goal_probs, prefix="q6_mlp")
    plot_goalrate(val["is_goal"], goal_probs, prefix="q6_mlp")
    plot_cumulative(val["is_goal"], goal_probs, prefix="q6_mlp")
    plot_reliability(val["is_goal"], goal_probs, prefix="q6_mlp")


    results = pd.DataFrame(search.cv_results_["params"])
    results["label"] = (results["mlp__hidden_layer_sizes"].astype(str) + ", alpha="
                    + results["mlp__alpha"].astype(str) + ", " + results["mlp__max_iter"].astype(str) + " epochs")
    results["train"] = search.cv_results_["mean_train_score"]
    results["cv"] = search.cv_results_["mean_test_score"]
    results = results.sort_values("cv")

    # Save 
    results[["label", "train", "cv"]].to_csv(figures / "q6_mlp_grid_results.csv", index=False)
    run.log({"grid_results": wandb.Table(dataframe=results[["label", "train", "cv"]])})

    # Save pipeline   
    model.mkdir(parents=True, exist_ok=True)
    model_path = model / "mlp.joblib"
    joblib.dump(best, model_path)
    artifact = wandb.Artifact("mlp", type="model")
    artifact.add_file(str(model_path))
    run.log_artifact(artifact)
    run.link_artifact(artifact, "wandb-registry-model/q6-models", aliases=["mlp"])
    print("Wandb run:", run.url)
    run.finish()

    plt.figure(figsize=(8, 12))
    plt.plot(results["train"], results["label"], "o", label="Training")
    plt.plot(results["cv"], results["label"], "o", label="Cross-validation")

    #
    best_row = results.iloc[-1]
    plt.axhline(len(results) - 1, color="red", linestyle="--", alpha=0.5)
    plt.plot(best_row["cv"], best_row["label"], "*", color="red", markersize=15,
             label=f"Best (CV AUC = {best_row['cv']:.4f})")

    plt.xlabel("AUC")
    plt.title("Grid search (3 folds)")
    plt.legend()
    plt.grid(alpha=0.4)
    plt.savefig(figures / "q6_mlp_grid_search.png", bbox_inches="tight")
    plt.close()




if __name__ == "__main__":
    # Run main() from the real module name. joblib saves
    
    from ift6758.data.milestone2_Q6_neural_network import main
    main()