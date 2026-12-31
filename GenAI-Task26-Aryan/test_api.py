"""End-to-End API Validation Script for Assignment 26 (Task 9).

Run after starting the FastAPI server (`uvicorn main:app --reload`):
    python3 test_api.py
"""

import os
import time
import requests

BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")


def run_validation():
    print(f"Testing FastAPI service at {BASE_URL}\n")

    # 1. Health check
    health_resp = requests.get(f"{BASE_URL}/health", timeout=15)
    print(f"[GET /health] Status: {health_resp.status_code}")
    print("Response:", health_resp.json())
    assert health_resp.status_code == 200, "Health check failed!"

    # 2. End-to-end /chat queries (RAG, Direct Chat, Out-of-Scope Grounding)
    test_cases = [
        ("RAG Query 1 (Leave Policy)", {"query": "How many paid annual leave and sick leave days do NovaTech employees get?", "use_rag": True}),
        ("RAG Query 2 (Learning Stipend)", {"query": "What is the annual learning and certification stipend for engineers?", "use_rag": True}),
        ("RAG Query 3 (Employee Directory)", {"query": "Who is the NLP Engineer at NovaTech and where are they located?", "use_rag": True}),
        ("RAG Query 4 (Out-of-Scope Refusal)", {"query": "What is the Wi-Fi password for the Mars space station?", "use_rag": True}),
        ("Direct Chat Query 5 (No RAG)", {"query": "Explain what FastAPI is in one sentence.", "use_rag": False}),
    ]

    for label, body in test_cases:
        t0 = time.perf_counter()
        resp = requests.post(f"{BASE_URL}/chat", json=body, timeout=30)
        client_ms = (time.perf_counter() - t0) * 1000
        print(f"\n=== {label} ===")
        print(f"HTTP Status: {resp.status_code} | Round-Trip Latency: {client_ms:.1f} ms")
        data = resp.json()
        if resp.status_code == 200:
            print(f"Mode:        {data['mode']} | Model: {data['model']}")
            print(f"Sources:     {data['sources']}")
            print(f"Answer:      {data['answer']}")
        else:
            print("Error body:", data)

    # 3. Verify Pydantic Request Validation rejects blank query with HTTP 422
    bad_resp = requests.post(f"{BASE_URL}/chat", json={"query": "   "}, timeout=15)
    print(f"\n=== Validation Check (Blank Query) ===")
    print(f"HTTP Status: {bad_resp.status_code} (expected 422)")
    assert bad_resp.status_code == 422, "Expected HTTP 422 for blank query!"
    print("Pydantic validation working cleanly.")


if __name__ == "__main__":
    run_validation()
