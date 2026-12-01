import wandb

import os
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibrationDisplay
from sklearn.metrics import RocCurveDisplay
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
from ift6758.data.milestone2_Q2 import load_dev_set, split_seed, val_fraction
import joblib



def load_data(data_dir="ift6758/data"):
    df = load_dev_set(data_dir)
    df["angle_abs"] = df["angle"].abs()
    n_total = len(df)
    df = df.dropna(subset=["distance", "angle_abs"])
    print(f"{n_total - len(df)} rows  dropped")

    train = df[df["split"]== "train"]
    val = df[df["split"]== "val"]
    return train, val


def train_model(train, features):
    # default LogisticRegression 
    clf = LogisticRegression()
    clf.fit(train[features], train["is_goal"])
    return clf


def goal_prob(clf, df, features):
    # Probability of the goal class
    goal_col = list(clf.classes_).index(1)
    return clf.predict_proba(df[features])[:, goal_col]


def random_baseline(n, seed=split_seed):
    rng = np.random.default_rng(seed)
    return rng.uniform(0, 1, size=n)

def save_plot(title, xlabel, ylabel, file_name):
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.legend()
    plt.grid(alpha=0.4)
    plt.savefig(Path("figures/milestone2") / file_name)


def plot_cumulative(y, goal_probs, prefix="q3"):
    plt.figure()
    plt.xlim(100, 0)
    for name, p in goal_probs.items():
        sorted = y.values[np.argsort(p)[::-1]]
        cum = np.cumsum(sorted) /sorted.sum() * 100
        plt.plot(np.linspace(100, 0, len(sorted)), cum, label=name)
    save_plot("Cumulative goals vs shot percentile", "Shot probability model percentile",
          "Cumulative proportion of goals (%)", f"{prefix}_cumulative_goals.png")

    
def plot_goalrate(y, goal_probs, prefix="q3"):
    plt.figure()
    plt.xlim(100, 0)
    for name, p in goal_probs.items():
        sorted = y.values[np.argsort(p)[::-1]]
        rates = []
        for split in np.array_split(sorted, 20):
            rates.append(split.mean() * 100)
        plt.plot(np.arange(97.5, 0, -5), rates, label=name)
    save_plot("Goal rate vs shot percentile", "Shot probability model percentile", "Goal rate (%)",
          f"{prefix}_goal_rate.png")


def plot_reliability(y, goal_probs, prefix="q3"):
    fig, axes = plt.subplots()
    for name, p in goal_probs.items():
        CalibrationDisplay.from_predictions(y, p, n_bins=10, name=name, ax=axes)
    save_plot("Reliability diagram","Mean predicted probability", "Fraction of goals", f"{prefix}_reliability.png")

def plot_roc(y, goal_probs, prefix="q3"):
    fig, ax = plt.subplots()
    for name, p in goal_probs.items():
        RocCurveDisplay.from_predictions(y, p, name=name, ax=ax)
    save_plot("ROC curves", "False positive rate", "True positive rate", f"{prefix}_roc.png")




def main():

    Path("figures/milestone2").mkdir(parents=True, exist_ok=True)
    Path("models/milestone2").mkdir(parents=True, exist_ok=True)

    models = {"distance": ["distance"],
              "angle": ["angle_abs"],
              "distance_angle": ["distance", "angle_abs"]
              ,}

    train, val = load_data()
    goal_probs = {}
    for name, features in models.items():

        run = wandb.init(entity="IFT6758-2026-B07", project="milestone2_Question3", name=f"q3-reg-{name}",
                         config={"model": "LogisticRegression (default)", "features": features},
                         tags=["milestone2_q3", "baseline"])

        clf = train_model(train, features)
        goal_probs[name] = goal_prob(clf, val, features)
        pred = goal_probs[name] >= 0.5
        accuracy = accuracy_score(val["is_goal"], pred)
        auc = roc_auc_score(val["is_goal"], goal_probs[name])
        print(name, "accuracy:", round(accuracy, 3), "AUC:", round(auc, 3))
        run.log({"validation_accuracy": accuracy, "validation_auc": auc})

        
        model_path = Path("models/milestone2") / f"logistic_regression_{name}.joblib"
        joblib.dump(clf, model_path)
        artifact = wandb.Artifact(f"logistic_regression_{name}", type="model")
        artifact.add_file(str(model_path))
        run.log_artifact(artifact)
        run.link_artifact(artifact, "wandb-registry-model/q3-logistic-regression", aliases=[name])
        run.finish()
    print("Accuracy(no goal):", round(1 - val["is_goal"].mean(),3))

    
    


    goal_probs["random"] = random_baseline(len(val))
    plot_roc(val["is_goal"], goal_probs)
    plot_goalrate(val["is_goal"], goal_probs)
    plot_cumulative(val["is_goal"], goal_probs)
    plot_reliability(val["is_goal"], goal_probs)

    api = wandb.Api()
    for name, features in models.items():
        version = api.artifact(f"wandb-registry-model/q3-logistic-regression:{name}")
        version.tags = ["milestone2_q3", "logistic-regression"] + features
        version.save()

if __name__ == "__main__":
    main()
    
