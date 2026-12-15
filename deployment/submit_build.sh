#!/bin/bash
# Milestone 3 - Question 5
# Submits the build defined in deployment/cloudbuild.yaml to Google Cloud Build.
# Run from anywhere:  bash deployment/submit_build.sh

REGION="us-central1"
PROJECT_ID="m3-ift6758b-7"


# This makes sure that we are uploading our code from the proper path.
# Don't change this line.
SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )

REPO_NAME="m3-images"
REGISTRY="us-central1-docker.pkg.dev"
IMAGE_NAME="nhl-streamlit-app"
SERVING_IMAGE_NAME="nhl-serving-app" # IFT6758 only

REPO_URI="${REGISTRY}/${PROJECT_ID}/${REPO_NAME}"

gcloud builds submit \
    --project=${PROJECT_ID} \
    --region=${REGION} \
    --config="${SCRIPT_DIR}/cloudbuild.yaml" \
    --substitutions=_IMAGE_URI="${REPO_URI}/${IMAGE_NAME}",_SERVING_IMAGE_URI="${REPO_URI}/${SERVING_IMAGE_NAME}" \
    "${SCRIPT_DIR}/../"