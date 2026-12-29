from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)

def test_health_check():
    response = client.get("/")

    assert response.status_code == 200
    assert response.json()['status'] == 'healthy'

def test_predict_churn():
    customer = {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 5,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 70.0,
        "TotalCharges": 350.0
    }

    response = client.post('/predict', json=customer)

    assert response.status_code == 200

    result = response.json()

    assert "churn_probability" in result
    assert "prediction" in result
    assert "prediction_label" in result

    assert 0 <= result["churn_probability"] <= 1
    assert result["prediction"] in [0, 1]

def test_predict_with_missing_field():
    customer = {
        "gender": "Male"
    }

    response = client.post('/predict', json=customer)

    assert response.status_code == 422

def test_ci_failure():
    assert 1 == 2
    
    