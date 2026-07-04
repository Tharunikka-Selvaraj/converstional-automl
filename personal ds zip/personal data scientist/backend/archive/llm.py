import google.generativeai as genai
import json

genai.configure(
    api_key="AQ.Ab8RN6JyrUwKABoiiSclQzAvJgqCuc3ep9Nc6V1xL0E-JxJzQQ"
)

model = genai.GenerativeModel("gemini-2.5-flash")

user_query = "Predict customer churn"

prompt = f"""
You are an AI Data Science Planner.

Detect the ML task.

Possible tasks:
- classification
- regression
- clustering
- timeseries

User request:
{user_query}

Return JSON only.
"""

response = model.generate_content(prompt)

result = response.text

# Remove markdown if Gemini adds it
result = result.replace("```json", "").replace("```", "").strip()

task_info = json.loads(result)

print(task_info)
print(type(task_info))
print(task_info["ml_task"])