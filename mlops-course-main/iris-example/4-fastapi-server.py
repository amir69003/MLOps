from fastapi import FastAPI
from pydantic import BaseModel
import torch

# module import
mymodel = __import__("2-model-lightning-consolidate")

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

# load the model
model = mymodel.IrisClassificationModel.load_from_checkpoint(
    "iris-model.ckpt", params=params
)

# Create FastAPI instance
app = FastAPI()


class IrisFeatures(BaseModel):
    """data class with type verification"""

    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


# Define prediction endpoint
@app.post("/predict")
def predict(data: IrisFeatures):

    test_data = [
        [data.sepal_length, data.sepal_width, data.petal_length, data.petal_width]
    ]

    predictions_train = model(torch.Tensor(test_data))
    print(predictions_train[0])

    pred_class = torch.argmax(predictions_train[0]).item()
    confidence = predictions_train[0][pred_class].item()
    return {"class": pred_class, "confidence": confidence}
