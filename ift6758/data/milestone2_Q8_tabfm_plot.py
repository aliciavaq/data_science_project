import matplotlib.pyplot as plt
import pandas as pd
import wandb

from ift6758.data.milestone2_Q3 import plot_cumulative, plot_goalrate, plot_reliability, plot_roc

from ift6758.data.milestone2_Q5 import entity, figures

def main():
    run = wandb.init(entity=entity, project="milestone2_Question8", name="q8-figures",
                     job_type="evaluation", tags=["milestone2_q8", "figures"])
    

    # TabFM predictions on both 2023/24 test sets 
    tabfm_dir = run.use_artifact(f"{entity}/milestone2_Question8/tabfm_predictions:latest").download()

    for test_set in ["regular", "playoffs"]:

        models_dir = run.use_artifact(f"{entity}/milestone2_Question7/q7_{test_set}_predictions:latest").download()
        
        # 5  models predictions from task 7 (milestone2_Q7.py)
        model_preds = pd.read_csv(f"{models_dir}/q7_{test_set}_predictions.csv")


        tabfm = pd.read_csv(f"{tabfm_dir}/tabfm_pred_{test_set}.csv")

        # Does an inner join on game_id + event_id for task 7 mode predictions and task 8 predictions
        df = model_preds.merge(tabfm[["game_id", "event_id", "TabFM"]], on=["game_id", "event_id"])
        #check if same lentgh
        print(test_set, len(model_preds), "Part 7 shots,", len(df), "matched with TabFM")   

        goal_probs = {}
        for col in df.columns:
            if col.startswith("prob_"):
                goal_probs[col.removeprefix("prob_")] = df[col].values
        goal_probs["TabFM"] = df["TabFM"].values

        prefix = f"q8_{test_set}"
        plot_roc(df["is_goal"], goal_probs, prefix=prefix)
        plot_goalrate(df["is_goal"], goal_probs, prefix=prefix)
        plot_cumulative(df["is_goal"], goal_probs, prefix=prefix)
        plot_reliability(df["is_goal"], goal_probs, prefix=prefix)
        plt.close("all")

        # add to  wandb
        run.log({f"{prefix}/{fig}": wandb.Image(f"{figures}/{prefix}_{fig}.png")
                 for fig in ["roc", "goal_rate", "cumulative_goals", "reliability"]})

    print("Wandb run:", run.url)
    run.finish()


if __name__ == "__main__":
    main()