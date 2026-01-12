from fastapi import FastAPI, UploadFile
from PIL import Image
from io import BytesIO


@app.post("/predict-image/")
async def predicct_upload_file(file: UploadFile):
    img = await file.read()

    # process image for prediction
    img = Image.open(BytesIO(img)).convert("L")
    img = np.array(img).astype("float32") / 255
    img = np.expand_dims(img, (0, -1))

    # predict the result
    result = ml_models["cnn"].predict(img).argmax(axis=-1)[0]
    return {"filename": file.filename, "result": str(result)}
