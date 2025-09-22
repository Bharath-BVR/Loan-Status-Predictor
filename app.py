from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib

# Load saved artifacts
model = joblib.load('loan_model.pkl')
label_encoders = joblib.load('label_encoders.pkl')
scaler = joblib.load('scaler.pkl')
imputer = joblib.load('imputer.pkl')
feature_names = joblib.load('feature_names.pkl') 

# -------------------------------
# Helper: Indian number formatting
# -------------------------------
def format_inr(amount):
    """Format number in Indian style: 1500000 -> 15,00,000"""
    s = str(int(amount))
    if len(s) <= 3:
        return f"₹{s}"
    else:
        last3 = s[-3:]
        rest = s[:-3]
        rest = ",".join([rest[max(i - 2, 0):i] for i in range(len(rest), 0, -2)][::-1])
        return f"₹{rest},{last3}"

# -------------------------------
# Prediction function
# -------------------------------
def predict_loan_eligibility(input_data):
    input_df = pd.DataFrame([input_data])

    # Encode categorical
    for col in input_df.select_dtypes(include=['object']).columns:
        if col in label_encoders:
            input_df[col] = input_df[col].apply(
                lambda x: x if x in label_encoders[col].classes_ else label_encoders[col].classes_[0]
            )
            input_df[col] = label_encoders[col].transform(input_df[col])

    # Handle missing values
    if input_df.isnull().sum().sum() > 0:
        input_df = pd.DataFrame(imputer.transform(input_df), columns=input_df.columns)

    # Reorder to match training features
    input_df = input_df.reindex(columns=feature_names, fill_value=0)

    # Scale numeric features
    numeric_cols = scaler.feature_names_in_
    input_df[numeric_cols] = scaler.transform(input_df[numeric_cols])

    # Predict
    prediction = model.predict(input_df)
    probability = model.predict_proba(input_df)

    # Result text
    result = "✅ LOAN APPROVED" if prediction[0] == 1 else "❌ LOAN REJECTED"
    color = "success" if prediction[0] == 1 else "danger"
    confidence = f"Confidence: {max(probability[0])*100:.2f}%"

    # Applicant info → formatted in Indian style
    total_income_value = input_data['ApplicantIncome_InRupees'] + input_data['CoApplicantIncome_InRupees']
    total_income = f"Total Income: {format_inr(total_income_value)}"
    loan_amount_formatted = f"Loan Amount: {format_inr(input_data['LoanAmount_InRupees'])}"

    # CIBIL interpretation (integer only)
    score = int(input_data['cibil_Score'])
    if score >= 750:
        cibil_interpretation = f"CIBIL Score: {score} (Excellent)"
    elif score >= 650:
        cibil_interpretation = f"CIBIL Score: {score} (Good)"
    elif score >= 550:
        cibil_interpretation = f"CIBIL Score: {score} (Fair)"
    else:
        cibil_interpretation = f"CIBIL Score: {score} (Needs Improvement)"

    # Feedback based on probability
    p = max(probability[0])
    if prediction[0] == 1:
        if p > 0.8: feedback = "🌟 Excellent application! High chance of approval with favorable terms."
        elif p > 0.6: feedback = "📋 Good application. Likely to be approved with standard terms."
        else: feedback = "ℹ️ Moderate application. May require additional documentation."
    else:
        if p > 0.8: feedback = "⚠️ Significant concerns detected. Consider improving CIBIL score or reducing loan amount."
        elif p > 0.6: feedback = "🔍 Application doesn't meet all criteria. Try with co-applicant or higher income."
        else: feedback = "💡 Borderline application. Small improvements could change the outcome."

    full_result = f"{result}\n\n{confidence}\n{cibil_interpretation}\n{total_income}\n{loan_amount_formatted}\n\n{feedback}"

    return full_result, color

# -------------------------------
# Flask App
# -------------------------------
app = Flask(__name__)

# Web Form Route
@app.route("/", methods=["GET", "POST"])
def home():
    full_result = None
    color = None
    if request.method == "POST":
        form_data = {k: request.form[k] for k in request.form}
        
        # Convert numeric fields (except Loan Term)
        for col in ['ApplicantIncome_InRupees','CoApplicantIncome_InRupees',
                    'LoanAmount_InRupees','cibil_Score']:
            form_data[col] = float(form_data[col])
        
        # Convert Loan Term from Months to Days
        months = float(form_data['Loan_Amount_Term_InDays'])
        form_data['Loan_Amount_Term_InDays'] = months * 30  # 1 month ≈ 30 days

        full_result, color = predict_loan_eligibility(form_data)

    return render_template("index.html", full_result=full_result, color=color)

# JSON API Route
@app.route("/predict", methods=["POST"])
def predict():
    try:
        input_data = request.get_json()

        # Convert numeric fields
        for col in ['ApplicantIncome_InRupees','CoApplicantIncome_InRupees',
                    'LoanAmount_InRupees','cibil_Score']:
            input_data[col] = float(input_data[col])

        # Convert Loan Term from Months to Days
        months = float(input_data['Loan_Amount_Term_InDays'])
        input_data['Loan_Amount_Term_InDays'] = months * 30

        # Run prediction
        full_result, color = predict_loan_eligibility(input_data)

        return jsonify({
            "prediction": full_result,
            "status": "approved" if color == "success" else "rejected"
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    print("🚀 Flask app running on http://127.0.0.1:5001")
    app.run(host="0.0.0.0", port=5001, debug=True)
