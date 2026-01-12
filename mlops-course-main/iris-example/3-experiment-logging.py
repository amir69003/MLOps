import torch
import optuna
import mlflow

mymodel = __import__("2-model-lightning-consolidate")

from pytorch_lightning.loggers import MLFlowLogger


def experiment(params, tid=""):
    """
    Define an experiment

    It returns a value to maximize
    """

    mlf_logger = MLFlowLogger(
        experiment_name="Iris Classif HPO",
        # run_name="id:" + str(tid),
        tracking_uri="http://localhost:5000/",
    )

    mlf_logger.log_hyperparams(
        {"l1_size": params["model"]["l1_size"], "l2_size": params["model"]["l2_size"]}
    )

    ptdata = torch.load("iris-torch-dataset.pt")
    X_train = ptdata["X_train"]
    y_train = ptdata["y_train"]
    X_test = ptdata["X_test"]
    y_test = ptdata["y_test"]

    modeltrainer = mymodel.IrisClassificationModelTrainer(params, logger=mlf_logger)
    modeltrainer.train_model(X_train, y_train, X_test, y_test)
    model = modeltrainer.get_model()

    predictions_test = []
    with torch.no_grad():
        predictions_test = model(X_test)

    accuracy = (
        torch.sum(torch.argmax(predictions_test, 1) == y_test)
        / predictions_test.shape[0]
    )
    mlf_logger.log_metrics({"test_acc": accuracy})

    return accuracy


def study_desc(trial):

    # Suggest values of the hyperparameters using a trial object.
    params = {
        "model": {
            "l1_size": trial.suggest_int("l1_size", 32, 128, step=32),
            "l2_size": trial.suggest_int("l2_size", 16, 64, step=16),
        },
        "data": {
            "nb_classes": 3,
            "nb_features": 4,
        },
        "training": {"lr": 0.01, "batch_size": 16, "max_epochs": 25},
    }

    return experiment(params, trial.number)


if __name__ == "__main__":

    ## Create a study object and optimize the objective function.

    mlflow.set_experiment("Iris class HPO")

    with mlflow.start_run():
        study = optuna.create_study(direction="maximize")
        study.optimize(study_desc, n_trials=10)

        # Log best parameters
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_val_loss", study.best_value)
