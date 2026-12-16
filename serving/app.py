"""
If you are in the same directory as this file (app.py), you can run run the app using gunicorn:
    
    $ gunicorn --bind 0.0.0.0:<PORT> app:app
    $ waitress-serve --listen=0.0.0.0:<PORT> app:app (windows)

gunicorn can be installed via:

    $ uv add gunicorn
    $ uv add flask waitress (windows)

"""
import os
from pathlib import Path
import logging
from flask import Flask, jsonify, request
import sklearn
import pandas as pd
import joblib
import wandb

REGISTRY="wandb-registry-model"
LOG_FILE = os.environ.get("FLASK_LOG", "flask.log")
app = Flask(__name__)

loaded_model=None
loaded_model_name = None

# Any initialization before the first request (e.g. load model, setup logging handler, etc.)
# goes here: this code runs once, when the app starts.

MODEL_DIR = Path(os.environ.get("MODEL_DIR", "models"))
DEFAULT_MODEL = os.environ.get("DEFAULT_MODEL", "q3-logistic-regression:distance")
DEFAULT_WORKSPACE = os.environ.get("DEFAULT_WORKSPACE", "IFT6758-2026-B07")

logging.basicConfig(filename=LOG_FILE, level=logging.INFO)


def load_model(registry_path, local_path, workspace=None):
    # If model exists, load from the local cache. If not, download from the wandb registry
    local_path = Path(local_path)
    local_path.mkdir(parents=True, exist_ok=True)
    files = list(local_path.glob("*.joblib"))

    if files :
        app.logger.info(f"Joblib file from {registry_path} already exists in {local_path}")
    else:
        app.logger.info(f"joblib file download from {registry_path}  into {local_path}")
        api = wandb.Api(overrides={"entity": workspace or DEFAULT_WORKSPACE})
        artifact =api.artifact(registry_path, type="model")
        artifact.download(root=str(local_path))
        files = list(local_path.glob("*.joblib"))
        if not files:
            raise FileNotFoundError(f"No joblib file found in {local_path}")

   # each folder contains only one model
    if len(files) != 1:
        raise ValueError(f"ERROR: ONly one joblib file can exist in  {local_path}.Found {len(files)}")
    
    model = joblib.load(files[0])
    if not hasattr(model, "feature_names_in_"):
        raise ValueError("Model  must contain distance and absolute length features")
    app.logger.info(f"Loaded {files[0]} (features:{list(model.feature_names_in_)})")
    return model
# Load the default model at runtime
try:
    #Note: ":" character not allowed in windows file name when saving
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    path = MODEL_DIR /DEFAULT_MODEL.replace(":", "_")
    loaded_model = load_model(f"{REGISTRY}/{DEFAULT_MODEL}",path,DEFAULT_WORKSPACE)
    loaded_model_name = DEFAULT_MODEL
    app.logger.info(f"Loaded default model: {DEFAULT_MODEL}")
except Exception:
    app.logger.exception(f"ERROR: Failed to load default model: {DEFAULT_MODEL}")





#  setup basic logging configuration

#  any other initialization before the first request (e.g. load default model)


@app.route("/logs", methods=["GET"])
def logs():
    """Reads data from the log file and returns them as the response"""
    try:
        with open(LOG_FILE, encoding="utf-8")  as f:
            log_entries = f.readlines()
    except OSError as e:
        app.logger.error(f"Could not read log file {LOG_FILE}: {e}")
        return jsonify({"ERROR": "Could not read log file"}), 404

    response = {"log": log_entries}
    return jsonify(response)  


@app.route("/download_registry_model", methods=["POST"])
def download_registry_model():
    """
    Handles POST requests made to http://IP_ADDRESS:PORT/download_registry_model

    The Wandb API key should be retrieved from the ${WANDB_API_KEY} environment variable.

    Chosen json for the schema:

        {
            workspace: (required),
            model: (required),
            version: (required) version index (ex: "v0") or alias (ex:"distance"),
        }
    
    """
    global loaded_model,loaded_model_name

    json = request.get_json() 
    app.logger.info(json)
    workspace = json.get("workspace")
    model_name = json.get("model")
    version = json.get("version")

    if not workspace or not model_name or not version:
        app.logger.error("One of workspace, model and version flieds missing")
        return jsonify({"ERROR": "Workspace, model and version are all required fields"}), 404
    name = f"{json['model']}:{json['version']}"

    try:
        new_model = load_model(f"{REGISTRY}/{name}",MODEL_DIR / name.replace(":", "_"),workspace)
    except Exception:
        app.logger.exception(f"Failed to load {name}. Current model: {loaded_model_name}")
        return jsonify({"loaded": False,"current_model": loaded_model_name}), 404


    app.logger.info(f"Model changed from {loaded_model_name} to {name}")
    loaded_model,loaded_model_name = new_model, name
    response = {"loaded":True, "current_model": loaded_model_name}
    app.logger.info(response)
    return jsonify(response)


@app.route("/predict", methods=["POST"])
def predict():
    """
    Handles POST requests made to http://IP_ADDRESS:PORT/predict

    Takes the shots dataframe as JSON imput and returns the goal probability of each shot


    """

    if loaded_model is None:
        app.logger.error("No model is currently loaded")
        response = jsonify({"ERROR": "No model loaded"})
        return response, 404
    json = request.get_json()
    app.logger.info(json)

    if not json:  
        app.logger.error("ERROR: no new shots")
        response = jsonify({"ERROR": "No new shots"})
        return response, 404

    shots_df = pd.DataFrame(json)

    missing = list(set(loaded_model.feature_names_in_) - set(shots_df.columns))
    if missing:
        app.logger.error(f"ERROR: missing columns {missing}")
        response = jsonify({"ERROR": f"missing columns {missing}"})
        return response, 404

    #same order as in training
    shots_df = shots_df[list(loaded_model.feature_names_in_)]

    p =loaded_model.predict_proba(shots_df)[:,1]
    app.logger.info(f" {len(shots_df)} new shot predictions using {loaded_model_name}")
    response = jsonify({"model":loaded_model_name,"predictions":p.tolist()})
    return response, 200