import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'backend')))

from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health_check():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_model_info():
    response = client.get("/api/model-info")
    assert response.status_code == 200
    data = response.json()
    assert isinstance(data, list)
    if len(data) > 0:
        assert "Model" in data[0]

def test_predictions_list():
    response = client.get("/api/predictions")
    assert response.status_code == 200
    assert isinstance(response.json(), list)

def test_login_invalid():
    response = client.post("/api/login", json={"username": "wrong", "password": "bad"})
    assert response.status_code == 401

def test_login_valid():
    response = client.post("/api/login", json={"username": "doctor", "password": "ckd2026"})
    assert response.status_code == 200
    assert "token" in response.json()
