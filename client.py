import requests

# URL of your running Flask app
URL = "https://loan-status-predictorx.onrender.com/"   # change to your Heroku URL after deployment

# Example JSON data
payload = {
    "Gender": "Male",
    "Married": "Yes",
    "Dependents": "0",
    "Education": "Graduate",
    "Self_Employed": "No",
    "Property_Area": "Urban",
    "ApplicantIncome_InRupees": 50000,
    "CoApplicantIncome_InRupees": 20000,
    "LoanAmount_InRupees": 1500000,
    "Loan_Amount_Term_InDays": 12,   # months, will be converted to days inside app
    "cibil_Score": 700
}

# Send POST request
response = requests.post(URL, json=payload)

# Print result
if response.status_code == 200:
    data = response.json()
    print("✅ Prediction Successful!")
    print("Status:", data.get("status"))
    print("Message:\n", data.get("prediction"))
else:
    print("❌ Error:", response.status_code, response.text)