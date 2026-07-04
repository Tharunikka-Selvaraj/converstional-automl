from dotenv import load_dotenv
import google.generativeai as genai
import json
import os
import google.generativeai as genai

# Load .env file
load_dotenv()

# Configure Gemini
genai.configure(
    api_key=os.getenv("GEMINI_API_KEY")
)

model = genai.GenerativeModel("gemini-2.5-flash")


def detect_task(query):

    prompt = f"""
    You are a machine learning task classifier.

    Possible values:
    classification
    regression
    clustering
    timeseries

    User Request:
    {query}

    Return ONLY JSON.

    Example:
    {{"ml_task":"classification"}}
    """

    response = model.generate_content(prompt)

    result = response.text.strip()
    result = result.replace("```json", "")
    result = result.replace("```", "").strip()

    task = json.loads(result)

    return task["ml_task"]