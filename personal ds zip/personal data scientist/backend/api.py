import os
import shutil
import sys
import tempfile
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from backend.services.integrated_pipeline import run_with_query

app = FastAPI(title="Predictive AI Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
async def root():
    return {"status": "ok", "message": "Predictive AI backend is running"}


@app.post("/run")
async def run_analysis(query: str = Form(...), file: UploadFile = File(...)):
    temp_dir = tempfile.mkdtemp()
    csv_path = os.path.join(temp_dir, file.filename)

    try:
        with open(csv_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        result = run_with_query(query, csv_path, use_sandbox=False)
        return result
    except Exception as exc:
        detail = str(exc)
        raise HTTPException(status_code=500, detail=detail)
    finally:
        try:
            if os.path.exists(csv_path):
                os.remove(csv_path)
            if os.path.exists(temp_dir):
                os.rmdir(temp_dir)
        except OSError:
            pass


@app.post("/chat")
async def chat_interaction(
    message: str = Form(...),
    history: str = Form("[]"),
    file: UploadFile = File(None)
):
    import json
    temp_dir = None
    csv_path = None

    if file is not None and file.filename:
        temp_dir = tempfile.mkdtemp()
        csv_path = os.path.join(temp_dir, file.filename)
        with open(csv_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

    try:
        history_list = json.loads(history)
        from backend.services.chat_service import get_chat_response
        result = get_chat_response(message, history_list, csv_path)
        return result
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    finally:
        try:
            if csv_path and os.path.exists(csv_path):
                os.remove(csv_path)
            if temp_dir and os.path.exists(temp_dir):
                os.rmdir(temp_dir)
        except OSError:
            pass


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.api:app", host="0.0.0.0", port=8000)
