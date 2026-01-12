import torch.nn as nn
import torch.optim as optim
import lightning as L


class IrisClassificationModel(L.LightningModule):
    """A Lightning module for classification of Iris dataset."""

    def __init__(
        self, input_dim, output_dim, l1_size=128, l2_size=64, learning_rate=0.01
    ):
        """The init function creates all the layers and elements needed for your model"""
        super().__init__()
        self.input_layer = nn.Linear(input_dim, l1_size)
        self.hidden_layer1 = nn.Linear(l1_size, l2_size)
        self.output_layer = nn.Linear(l2_size, output_dim)
        self.relu = nn.ReLU()

        self.in_dim = input_dim
        self.out_dim = output_dim
        self.lr = learning_rate

        self.criterion = nn.CrossEntropyLoss()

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
        return loss

    def configure_optimizers(self):
        """Defines which optimizer will be used with you model and how to instantiate it.

        The model parameters to fit are identified from the internal description of the model
        """
        return optim.Adam(self.parameters(), lr=self.lr)

    def validation_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self(x)
        loss = self.criterion(y_hat, y)
        self.log("validation_loss", loss, prog_bar=True)
        return loss


if __name__ == "__main__":
    """Example of training with a lightning module"""
    from torch.utils.data import DataLoader, TensorDataset
    import torch

    ptdata = torch.load("iris-torch-dataset.pt")
    X_train = ptdata["X_train"]
    y_train = ptdata["y_train"]
    X_test = ptdata["X_test"]
    y_test = ptdata["y_test"]

    dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(dataset, batch_size=16)

    validation_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=16)

    # model definition
    model = IrisClassificationModel(4, 3)

    # train model
    trainer = L.Trainer(fast_dev_run=False, max_epochs=100)
    trainer.fit(
        model,
        train_loader,
        val_dataloaders=validation_loader,
    )

    trainer.save_checkpoint("iris-model.ckpt")
