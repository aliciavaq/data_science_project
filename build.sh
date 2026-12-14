# Milestone 3 - Question 4 
#!/bin/bash
# Builds the images (run from the repository root)

docker build -t ift6758/streamlit:latest -f Dockerfile .
docker build -t ift6758/serving:latest -f Dockerfile.serving .