from flask import Flask, request, render_template
import pickle
import numpy as np
import os

app = Flask(__name__)

models_dir = os.path.join(os.getcwd(), 'models')

svc_model = pickle.load(open(os.path.join(models_dir, 'SVC_model.pkl'), 'rb'))
knn_model = pickle.load(open(os.path.join(models_dir, 'KNeighborsClassifier_model.pkl'), 'rb'))
logistic_regression_model = pickle.load(open(os.path.join(models_dir, 'LogisticRegression_model.pkl'), 'rb'))
decision_tree_model = pickle.load(open(os.path.join(models_dir, 'DecisionTreeClassifier_model.pkl'), 'rb'))
voting_classifier_model = pickle.load(open(os.path.join(models_dir, 'voting_classifier.pkl'), 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        try:
            
            
            pregnancies = float(request.form['pregnancies'])
            glucose = float(request.form['glucose'])
            blood_pressure = float(request.form['blood_pressure'])
            skin_thickness = float(request.form['skin_thickness'])
            insulin = float(request.form['insulin'])
            bmi = float(request.form['bmi'])
            diabetes_pedigree_function = float(request.form['dpf'])
            age = float(request.form['age'])

            
            
            input_data = np.array([[pregnancies, glucose, blood_pressure, skin_thickness,
                                    insulin, bmi, diabetes_pedigree_function, age]])

            
            
            prediction = voting_classifier_model.predict(input_data)
            result = 'Diabetic' if prediction[0] == 1 else 'Not Diabetic'
        except ValueError:
            return render_template('index.html', prediction_text='Invalid input. Please enter numeric values.')

        return render_template('index.html', prediction_text=f'Result: {result}')

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)
