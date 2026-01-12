import torch.nn as nn
import torch.optim as optim
import lightning as L
from torch.utils.data import DataLoader, TensorDataset
import torch
import mlflow
from pytorch_lightning.loggers import MLFlowLogger

# -- define the logging information
mlflow.set_experiment("Iris class")


class IrisClassificationModel(L.LightningModule):
    """A Lightning module for classification of Iris dataset."""

    def __init__(self, params):
        """The init function creates all the layers and elements needed for your model"""
        super().__init__()
        self.params = params
        self.input_layer = nn.Linear(
            params["data"]["nb_features"], params["model"]["l1_size"]
        )
        self.hidden_layer1 = nn.Linear(
            params["model"]["l1_size"], params["model"]["l2_size"]
        )
        self.output_layer = nn.Linear(
            params["model"]["l2_size"], params["data"]["nb_classes"]
        )
        self.relu = nn.ReLU()

        self.criterion = nn.CrossEntropyLoss()

        # -- log some model parameters
        mlflow.log_params(
            {
                "learning_rate": params["training"]["lr"],
                "batch_size": params["training"]["batch_size"],
                "epochs": params["training"]["max_epochs"],
            }
        )

    def forward(self, x):
        """This is the description of what's happen when data goes through your model.
        Imagine at inference what how the layer transforms your data"""
        out = self.relu(self.input_layer(x))
        out = self.relu(self.hidden_layer1(out))
        out = self.output_layer(out)
        return out

    def training_step(self, batch, batch_idx):
        """This is the part of the training loop to prepare the model update.
        -> it do something with the model and a data batch
        -> it computes a scalar (the loss)
        -> it returns the loss (with gradient information)

        Do not worry about zero grad ... everything is managed for you!

        """
        x, y = batch
        y_hat = self(x)
        loss = self.criterion(y_hat, y)

        # -- log some metrics along the training process
        self.log("train_loss", loss, prog_bar=True, on_epoch=True)
        return loss

    def configure_optimizers(self):
        """Defines which optimizer will be used with you model and how to instantiate it.

        The model parameters to fit are identified from the internal description of the model
        """
        return optim.Adam(self.parameters(), lr=self.params["training"]["lr"])

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.criterion(y_hat, y)

        # -- log some metrics along the training process
        self.log("validation_loss", loss, prog_bar=True)

        return loss


class IrisClassificationModelTrainer:
    """
    Implementation of a class to embed the training procedure
    """

    def __init__(self, params, **args):
        self.params = params
        self.model = None
        self.trainer = L.Trainer(
            max_epochs=self.params["training"]["max_epochs"], **args
        )

    def get_model(self):
        return self.model

    def train_model(self, X, y, X_val=None, y_val=None):
        dataset = TensorDataset(X, y)
        train_loader = DataLoader(
            dataset, batch_size=self.params["training"]["batch_size"]
        )

        if X_val is not None and y_val is not None:
            validation_loader = DataLoader(
                TensorDataset(X_val, y_val),
                batch_size=self.params["training"]["batch_size"],
            )
        else:
            validation_loader = None

        # model definition
        self.model = IrisClassificationModel(self.params)

        # train model
        self.trainer.fit(
            self.model,
            train_loader,
            val_dataloaders=validation_loader,
        )


if __name__ == "__main__":
    params = {
        "model": {
            "l1_size": 128,
            "l2_size": 64,
            "learning_rate": 0.01,
        },
        "data": {
            "nb_classes": 3,
            "nb_features": 4,
        },
        "training": {"lr": 0.01, "batch_size": 16, "max_epochs": 100},
    }

    with mlflow.start_run():
        mlf_logger = MLFlowLogger(
            experiment_name="Iris class",
            tracking_uri="http://localhost:5000",
            run_id=mlflow.active_run().info.run_id,
        )

        ptdata = torch.load("iris-torch-dataset.pt")
        X_train = ptdata["X_train"]
        y_train = ptdata["y_train"]
        X_test = ptdata["X_test"]
        y_test = ptdata["y_test"]

        # -- use the mlflow logger in the lightning trainer
        modeltrainer = IrisClassificationModelTrainer(
            params, fast_dev_run=False, logger=mlf_logger
        )
        modeltrainer.train_model(X_train, y_train, X_test, y_test)

        # -- log the model as a specific artifact
        mlflow.pytorch.log_model(
            modeltrainer.get_model(),
            name="final_model",
        )
