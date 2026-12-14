#!/bin/bash
# Milestone 3 - Question 4
# Runs the containers without docker compose.
# Prerequisite: export WANDB_API_KEY=...

# Shared network so that streamlit can reach "serving" by name
docker network create ift6758-net 2>/dev/null || true

# Prediction service (receives the Wandb key, runs in the background)
docker run -d --rm --name serving --network ift6758-net \
    -p 5001:5000 \
    -e WANDB_API_KEY=${WANDB_API_KEY} \
    ift6758/serving:latest

# Streamlit app (foreground) -> http://localhost:8501
docker run --rm --name streamlit --network ift6758-net \
    -p 8501:8501 \
    -e SERVING_IP=serving -e SERVING_PORT=5000 \
    ift6758/streamlit:latest