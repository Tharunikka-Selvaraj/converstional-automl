import requests

from pathlib import Path

BASE_URL = "http://localhost:8000"


def run_analysis(query: str, file_path: str):
    url = f"{BASE_URL}/run"
    with open(file_path, "rb") as csv_file:
        files = {"file": (Path(file_path).name, csv_file, "text/csv")}
        data = {"query": query}
        response = requests.post(url, files=files, data=data)
        response.raise_for_status()
        return response.json()
