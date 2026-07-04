import importlib.util
import json
import os
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

# Load LLM and sandbox credentials from .env
load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
E2B_API_KEY = os.getenv("E2B_API_KEY")

# Optional imports for sandbox / LLM integration
try:
    import google.generativeai as genai
except ImportError:
    genai = None

try:
    from e2b import Sandbox
except ImportError:
    Sandbox = None

ML_PIPELINE_RUN_PATH = Path(__file__).resolve().parents[2] / "ml_pipeline" / "ml pipeline" / "run.py"


def _load_run_module():
    if not ML_PIPELINE_RUN_PATH.exists():
        raise FileNotFoundError(f"Could not find run.py at {ML_PIPELINE_RUN_PATH}")

    spec = importlib.util.spec_from_file_location("ml_pipeline_run", str(ML_PIPELINE_RUN_PATH))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _clean_json(text: str) -> str:
    result = text.strip()
    result = result.replace("```json", "")
    result = result.replace("```", "")
    return result


def _require_model():
    if genai is None:
        raise ImportError(
            "google.generativeai is not installed. Install with `pip install google-generativeai`."
        )
    if GEMINI_API_KEY is None:
        raise EnvironmentError("GEMINI_API_KEY is not set in .env")

    genai.configure(api_key=GEMINI_API_KEY)
    return genai.GenerativeModel("gemini-2.5-flash")


def detect_task(query: str) -> str:
    model = _require_model()

    prompt = f"""
You are a machine learning task classifier.

Possible values:
- classification
- regression
- clustering
- timeseries

User Request:
{query}

Return ONLY valid JSON.

Example:
{{"ml_task":"classification"}}
"""

    response = model.generate_content(prompt)
    text = _clean_json(response.text)
    data = json.loads(text)
    return data["ml_task"]


def detect_target(query: str, columns: list[str]) -> str:
    model = _require_model()

    prompt = f"""
You are a target column detector for a dataset.

Dataset Columns:
{columns}

User Goal:
{query}

Return ONLY valid JSON.

Example:
{{"target_column":"Churn"}}
"""

    response = model.generate_content(prompt)
    text = _clean_json(response.text)
    data = json.loads(text)
    return data["target_column"]


def create_sandbox():
    if Sandbox is None:
        raise ImportError("e2b is not installed. Install with `pip install e2b`.")
    if E2B_API_KEY is None:
        raise EnvironmentError("E2B_API_KEY is not set in .env")

    os.environ["E2B_API_KEY"] = E2B_API_KEY
    sandbox = Sandbox.create()
    return sandbox


def install_packages(sandbox, packages: list[str]):
    sandbox.commands.run("pip install " + " ".join(packages))


def upload_dataset(sandbox, local_path: str) -> str:
    remote_path = f"/tmp/{Path(local_path).name}"
    with open(local_path, "rb") as file:
        sandbox.files.write(remote_path, file.read())
    return remote_path


def run_pipeline(csv_path: str):
    run_module = _load_run_module()
    return run_module.run_pipeline(csv_path)


def run_with_query(query: str, csv_path: str, use_sandbox: bool = False):
    data = pd.read_csv(csv_path)
    task = detect_task(query)
    target = detect_target(query, list(data.columns))

    result = run_pipeline(csv_path)
    output = {
        "query": query,
        "detected_task": task,
        "detected_target": target,
        "pipeline_result": result,
    }

    if use_sandbox:
        sandbox = create_sandbox()
        install_packages(sandbox, ["pandas", "scikit-learn"])
        remote_csv = upload_dataset(sandbox, csv_path)
        sandbox_result = sandbox.commands.run(
            f"python3 -c \"import pandas as pd; df = pd.read_csv('{remote_csv}'); print('Sandbox dataset rows:', len(df))\""
        )
        output["sandbox"] = {
            "sandbox_id": sandbox.sandbox_id,
            "sandbox_stdout": sandbox_result.stdout,
        }

    return output


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Integrate LLM, sandbox, and ML pipeline.")
    parser.add_argument("--csv", required=True, help="Path to the CSV dataset")
    parser.add_argument("--query", required=True, help="Natural language description of the task")
    parser.add_argument("--sandbox", action="store_true", help="Run a sandbox sanity check")
    args = parser.parse_args()

    output = run_with_query(args.query, args.csv, use_sandbox=args.sandbox)
    print(json.dumps(output, indent=2))
