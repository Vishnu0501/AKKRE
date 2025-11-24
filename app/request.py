import requests
import json

resp = requests.post(
    "http://127.0.0.1:8000/query",
    json={"question": "effects of sleep deprivation?"}
)

print(resp.json())
