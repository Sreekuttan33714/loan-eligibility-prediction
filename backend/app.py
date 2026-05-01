from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np

app = Flask(__name__)

# Load model
model = joblib.load('loan_model.pkl')
feature_names = joblib.load('feature_names.pkl')
print("Features:", feature_names)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        # Frontend-ൽ നിന്ന് values എടുക്കുക
        gender       = int(data.get('gender', 1))
        married      = int(data.get('married', 1))
        dependents   = int(data.get('dependents', 0))
        education    = int(data.get('education', 0))
        self_employed= int(data.get('self_employed', 0))
        income       = float(data.get('income', 5000))
        co_income    = float(data.get('co_income', 0))
        loan_amount  = float(data.get('loan_amount', 150))
        loan_term    = float(data.get('loan_term', 360))
        credit       = float(data.get('credit', 1))
        property_area= int(data.get('property_area', 1))

        features = np.array([[
            gender, married, dependents, education,
            self_employed, income, co_income,
            loan_amount, loan_term, credit, property_area
        ]])

        prediction   = model.predict(features)[0]
        probability  = model.predict_proba(features)[0]
        confidence   = round(float(max(probability)) * 100, 1)

        return jsonify({
            'approved'  : bool(prediction),
            'confidence': confidence,
            'message'   : 'Loan Approved ✅' if prediction == 1 else 'Loan Rejected ❌'
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)