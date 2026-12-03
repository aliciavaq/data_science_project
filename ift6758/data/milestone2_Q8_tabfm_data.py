

from pathlib import Path
from ift6758.data.milestone2_Q2 import load_dev_set, load_test_set
from ift6758.data.milestone2_Q4 import load_feature_table
from ift6758.data.milestone2_Q5 import data, numeric_features, categorical_features,entity

import wandb

dir = Path("tabfm_data")
feature_set =["game_id","event_id","is_goal"] + numeric_features + categorical_features


def process_data(df):

    df = df.copy()
    df["angle_abs"] =df["angle"].abs()
    df = df.dropna(subset=["distance", "angle_abs"])
    # numeric features
    df[numeric_features]= df[numeric_features].astype(float)

    # text features: We initially  chose to use the string "None" for NaN.However, from the Github implementation,
    # of TabFM, it handles Nan row values. We then kept the NaNs.
    # source :https://github.com/google-research/tabfm/blob/main/tabfm/src/classifier_and_regressor.py
    # for c in categorical_features:
        #df[c] = df[c].fillna("none").astype(str) 

    return df[feature_set]


def main():

    dir.mkdir(exist_ok=True)

    # Load training set
    dev = load_feature_table(load_dev_set(data), data,data /"processed"/"previous_events.csv")
    train = process_data(dev[dev["split"] == "train"])
    train.to_csv(dir/ "tabfm_train.csv", index=False)
    print(f"Number of shots(train): {len(train)}")

    # Test sets(2023-24) with its previous_events cache 
    for game_type, name in [("Regular season", "regular"), ("Playoffs", "playoffs")]:
        shots = load_test_set(data, game_type)
        test = process_data(load_feature_table(shots, data, data/"processed"/"previous_events_2023.csv"))
        test.to_csv(dir/f"tabfm_test_{name}.csv", index=False)

        print(f"Number of shots(test): {len(test)}")


    run = wandb.init(entity=entity, project="milestone2_Question8", name="q8_tabfm_data",
                     job_type="prepare_csv")
    artifact = wandb.Artifact("tabfm_data", type="dataset")
    artifact.add_dir(str(dir))
    run.log_artifact(artifact)
    run.finish()    


if __name__ == "__main__":

    main()
    