import requests

url = 'http://localhost:8000/predict'

customer = {
    "customerid": "7590-VHVEG",
    "gender": "female",
    "seniorcitizen": 0,
    "partner": "yes",
    "dependents": "no",
    "tenure": 12,
    "phoneservice": "yes",
    "multiplelines": "no",
    "internetservice": "fiber_optic",
    "onlinesecurity": "no",
    "onlinebackup": "yes",
    "deviceprotection": "no",
    "techsupport": "no",
    "streamingtv": "yes",
    "streamingmovies": "no",
    "contract": "month-to-month",
    "paperlessbilling": "yes",
    "paymentmethod": "electronic_check",
    "monthlycharges": 75.5,
    "totalcharges": 905.5
}

response = requests.post(url, json=customer)

print('Status:', response.status_code)

result = response.json()
print(result)

if result['churn']:
    print('Sending promo email to', customer['customerid'])
else:
    print('Not sending promo email to', customer['customerid'])