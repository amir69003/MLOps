#!/bin/bash



## 0. Create your virtual environment 

python -m venv venv
source venv/bin/activate

### create a simple setup file
echo "ipykernel
matplotlib
numpy
pandas
scikit-learn
torch
pipx" > requirements.txt

### install the library
pip install -r requirements.txt

### -> at this stage, you can add the
git init
git add requirements.txt

## 1. Data management: create a DVC storage

### installation of DVC in a dedicated environment
pipx install pipx

### initiate the repo
dvc init

echo "venv
.dvc
__pycache__" > .gitignore

git add .gitignore iris.csv meta-data.json
git commit -m "Initial commit"

### Manually preprocess the data to create a 'iris-torch-dataset.pt' with torch tensors

python 1-data-engineering.py

dvc add ./iris-torch-dataset.pt
git add .gitignore iris-torch-dataset.pt.dvc

### Create a DVC pipeline (TO BE DONE)

dvc add stage ...


## 2. Create an easy to manipulate model

### Definition of lightning
pip install lightning
echo "lightning" >> requirements.txt
echo "lightning_logs" >> .gitignore

# -- illustrate the transformation of the notebook code into different version of the 


### Run a lighting model training (with parameters)
python ./2-model-lightning-consolidate.py


pip install optuna
echo "optuna" >> requirements.txt


pip install mlflow
echo "mlflows" >> requirements.txt
echo "mlruns" >> .gitignore
echo "mlflow.db" >> .gitignore

#-- in the current directory, run mlflow
mlflow server --port 5000

#-- go to the user interface: http://localhost:5000/

#-- run the scripts 3-experiment-logging.py to run different experiments and collect there metrics
#-- explore metrics through the MLFlow interface

#-- if necessary clean the deleted experiments
mlflow gc --tracking-uri localhost:5000


# Second Part -- Deployment

pip install fastapi

# run
uvicorn 4-fastapi-server:app --reload

#-- got to the user interface "swaggerUI": http://127.0.0.1:8000/docs
#   -> clic the 'Try it out' button (right below the /predict)
#   -> fill the JSON and execute to get the answer
