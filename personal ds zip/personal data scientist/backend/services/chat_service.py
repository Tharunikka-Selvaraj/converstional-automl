import os
import json
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

try:
    import google.generativeai as genai
except ImportError:
    genai = None

from backend.services.integrated_pipeline import run_with_query

def _clean_json(text: str) -> str:
    result = text.strip()
    if result.startswith("```json"):
        result = result[7:]
    if result.endswith("```"):
        result = result[:-3]
    return result.strip()

def _require_model(model_name="gemini-2.5-flash"):
    if genai is None:
        raise ImportError(
            "google.generativeai is not installed. Install with `pip install google-generativeai`."
        )
    if not GEMINI_API_KEY:
        raise EnvironmentError("GEMINI_API_KEY is not set in .env")

    genai.configure(api_key=GEMINI_API_KEY)
    return genai.GenerativeModel(model_name)

def check_ml_intent(query: str, has_file: bool) -> bool:
    if not has_file:
        return False
    try:
        model = _require_model()
        prompt = f"""
You are a developer assistant. Determine if the user is asking to train/run a machine learning model, run a predictive pipeline, build a classifier or regressor, or run predictive analytics on their dataset.
If they are just asking general questions about columns, shape, or describing the data, answer false.

User Query: "{query}"

Return ONLY a valid JSON object with the key "run_ml" (boolean).
Example:
{{"run_ml": true}}
"""
        response = model.generate_content(prompt)
        text = _clean_json(response.text)
        data = json.loads(text)
        return bool(data.get("run_ml", False))
    except Exception as e:
        print("Error checking ML intent:", e)
        # Fallback to keyword matching
        keywords = ["predict", "train", "model", "classify", "regression", "automl", "run analysis", "pipeline", "predictive"]
        return any(kw in query.lower() for kw in keywords)

def get_chat_response(message: str, history: list, file_path: str = None) -> dict:
    has_file = file_path is not None and os.path.exists(file_path)
    
    df_info = ""
    df_head_str = ""
    df_shape = None
    columns = []
    
    if has_file:
        try:
            df = pd.read_csv(file_path)
            df_shape = df.shape
            columns = list(df.columns)
            df_head_str = df.head(5).to_markdown()
            df_info = f"""
The user has uploaded a dataset.
- Shape: {df_shape[0]} rows, {df_shape[1]} columns
- Columns: {', '.join(columns)}
- Preview (first 5 rows):
{df_head_str}
"""
        except Exception as e:
            df_info = f"Failed to load the uploaded file: {str(e)}"

    # 1. Determine if we should trigger AutoML pipeline
    run_ml = check_ml_intent(message, has_file)
    pipeline_result = None
    
    if run_ml:
        try:
            # Execute AutoML pipeline
            pipeline_result = run_with_query(message, file_path, use_sandbox=False)
        except Exception as e:
            pipeline_result = {"error": f"Failed to run the predictive pipeline: {str(e)}"}

    # 2. Build system instructions
    system_instruction = f"""
You are a world-class AI Data Scientist and Machine Learning assistant (similar to Julius AI).
You help users explore datasets, perform statistical analyses, run AutoML pipelines, and explain modeling insights.

{df_info}

Guidelines:
- Keep your answers interactive, clear, and professional.
- Use markdown tables, bullets, and formatting to make your answers easy to read.
- If the user asks general questions about the dataset, use the provided columns/preview context to answer.
- If the user requests predictive modeling, notice that we have ALREADY run the AutoML pipeline behind the scenes.
  Here are the results of the pipeline execution:
  {json.dumps(pipeline_result, indent=2) if pipeline_result else "No ML pipeline has been executed for this turn."}
  
  Your job is to explain these results clearly and concisely to the user:
  - Mention what task was detected (e.g. classification, regression).
  - Mention what target column was selected.
  - Summarize the performance of the best model (e.g., Accuracy, R2 score) and compare it against the baseline.
  - Explain the next steps (e.g. feature importance, predictions).
  Do NOT reveal the raw JSON response directly unless asked, but present its contents beautifully.
"""

    # 3. Call Gemini
    model = _require_model()
    # Configure system instruction
    model = genai.GenerativeModel(
        model_name="gemini-2.5-flash",
        system_instruction=system_instruction
    )
    
    # Format history for Gemini
    # Gemini contents parameter expects roles: 'user' and 'model'
    gemini_contents = []
    for turn in history:
        role = "user" if turn.get("role") == "user" else "model"
        gemini_contents.append({
            "role": role,
            "parts": [turn.get("content", "")]
        })
        
    # Append current message
    current_prompt = message
    if pipeline_result:
        # Give Gemini explicit guidance that the model execution succeeded
        current_prompt += f"\n\n[System Info: AutoML pipeline executed successfully. Best model: {pipeline_result.get('pipeline_result', {}).get('automl_report', {}).get('best_model', 'N/A')}]"
        
    gemini_contents.append({
        "role": "user",
        "parts": [current_prompt]
    })
    
    try:
        response = model.generate_content(gemini_contents)
        response_text = response.text
    except Exception as e:
        response_text = f"An error occurred while generating response: {str(e)}"
        
    return {
        "response": response_text,
        "run_ml": run_ml,
        "pipeline_result": pipeline_result,
        "dataset_metadata": {
            "shape": df_shape,
            "columns": columns
        } if has_file else None
    }
