import torch
import optuna

mymodel = __import__("2-model-lightning-consolidate")


def experiment(params):
    """
    Define an experiment

    It returns a value to maximize
    """

    ptdata = torch.load("iris-torch-dataset.pt")
    X_train = ptdata["X_train"]
    y_train = ptdata["y_train"]

    modeltrainer = mymodel.IrisClassificationModelTrainer(params)
    # modeltrainer.train_model(X_train, y_train)
    modeltrainer.train_model(X_train, y_train)
    model = modeltrainer.get_model()

    X_test = ptdata["X_test"]
    y_test = ptdata["y_test"]

    predictions_test = []
    with torch.no_grad():
        predictions_test = model(X_test)

    accuracy = (
        torch.sum(torch.argmax(predictions_test, 1) == y_test)
        / predictions_test.shape[0]
    )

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

    return experiment(params)


if __name__ == "__main__":

    ## Create a study object and optimize the objective function.
    study = optuna.create_study(direction="maximize")
    study.optimize(study_desc, n_trials=10)

    print(study.best_params)
