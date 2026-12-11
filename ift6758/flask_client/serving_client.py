import json
import requests
import pandas as pd
import logging


logger = logging.getLogger(__name__)


class ServingClient:
    def __init__(self, ip: str = "0.0.0.0", port: int = 5000, features=None):
        self.base_url = f"http://{ip}:{port}"
        logger.info(f"Initializing client; base URL: {self.base_url}")

        if features is None:
            features = ["distance","angle_abs"]
        self.features = features

        # any other potential initialization

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Formats the inputs into an appropriate payload for a POST request, and queries the
        prediction service. Retrieves the response from the server, and processes it back into a
        dataframe that corresponds index-wise to the input dataframe.
        
        Args:
            X (Dataframe): Input dataframe to submit to the prediction service.
        """
        payload = X[self.features].to_json()
        response = requests.post(f"{self.base_url}/predict", json=json.loads(payload))

        if response.status_code != 200:
            logger.error(f"/predict failed ({response.status_code}): {response.text}")
            raise RuntimeError(response.text)

        return pd.DataFrame(
            {"goal_prob": response.json()["predictions"]},
            index=X.index)

    def logs(self) -> dict:
        """Get server logs"""
        return requests.get(f"{self.base_url}/logs").json()


    def download_registry_model(self, workspace: str, model: str, version: str) -> dict:
        """
        Triggers a "model swap" in the service; the workspace, model, and model version are
        specified and the service looks for this model in the model registry and tries to
        download it. 

        See more here:

            https://docs.coreweave.com/products/registry/download_use_artifact
        
        Args:
            workspace (str): The Wandb workspace
            model (str): The model in the Wandb registry to download
            version (str): The model version to download
        """
        response = requests.post(f"{self.base_url}/download_registry_model",json={"workspace": workspace, "model": model, "version": version}).json()
        logger.info(f"download_registry_model:{response}")
        return response