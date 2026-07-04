from fastapi import FastAPI, UploadFile, File
import shutil
import tempfile
import os

from run import run_pipeline

app = FastAPI(title="AutoML Sandbox API")


@app.get("/")
def home():
    return {"message": "AutoML Sandbox API Running"}


@app.post("/train")
async def train(file: UploadFile = File(...)):

    # Create temporary file
    temp_dir = tempfile.mkdtemp()
    csv_path = os.path.join(temp_dir, file.filename)

    with open(csv_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    result = run_pipeline(csv_path)

    return result
