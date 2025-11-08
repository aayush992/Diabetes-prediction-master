# Diabetes Prediction Web App

A Flask web app that predicts diabetes risk using an ensemble (Voting Classifier) of SVM, KNN, Logistic Regression, and Decision Tree trained on the Pima Indians Diabetes dataset.

### Features
- Web form to collect patient metrics
- Ensemble model prediction (hard voting)
- Pretrained models included in `models/`
- Reproducible training script (`train.py`)

### Project Structure
```
.
├── app.py                     # Flask app entrypoint
├── train.py                   # Model training and export script
├── diabetes.csv               # Dataset (Pima Indians Diabetes)
├── models/                    # Saved model artifacts (.pkl)
│   ├── DecisionTreeClassifier_model.pkl
│   ├── KNeighborsClassifier_model.pkl
│   ├── LogisticRegression_model.pkl
│   ├── SVC_model.pkl
│   └── voting_classifier.pkl
├── templates/
│   └── index.html             # UI template
├── static/
│   └── diabetes1.jpg          # Background image
└── README.md
```

### Quickstart
1. Create and activate a virtual environment
```bash
python -m venv .venv
. .venv/Scripts/Activate.ps1   # PowerShell on Windows
# On cmd.exe: .venv\Scripts\activate.bat
# On Unix: source .venv/bin/activate
```

2. Install dependencies
```bash
pip install -r requirements.txt
```

3. Run the app
```bash
python app.py
```
The app starts on `http://127.0.0.1:5000/`.

### Train or Re-train Models
If you want to tune and regenerate the models:
```bash
python train.py
```
This will:
- Load `diabetes.csv`
- Grid-search hyperparameters for SVM, KNN, Logistic Regression, Decision Tree
- Train a `VotingClassifier`
- Save all models to the current folder (already included in the repo under `models/` for the app)

Note: `app.py` reads models from `models/`. If you retrain, copy the newly generated `.pkl` files into the `models/` folder, replacing the existing ones.

### API
- `GET /` renders the form UI
- `POST /predict` accepts form fields:
  - `pregnancies`, `glucose`, `blood_pressure`, `skin_thickness`, `insulin`, `bmi`, `dpf`, `age`
  Returns a rendered page with the prediction text.

### Requirements
See `requirements.txt`. Key packages:
- Flask
- numpy
- scikit-learn
- pandas

### Run with a different port
```bash
set FLASK_RUN_PORT=8000   # Windows PowerShell: $env:FLASK_RUN_PORT=8000
python app.py
```

### Deployment (GitHub + any Python host)
- Commit all files to a GitHub repo
- Ensure `requirements.txt` is present so platforms can install dependencies
- For containerized deploys, add a simple `Dockerfile` (optional)

## Deployment

Below are simple options to deploy this Flask app.

1) Run locally (already documented above)

2) Deploy to a PaaS (Heroku / Render / Railway)

- Make sure `requirements.txt` contains `gunicorn` (this repo includes it).
- Add the `Procfile` included in the repo (contents: `web: gunicorn app:app`).
- Push to your Git remote and follow the host's Git-deploy instructions.

3) Containerized deploy (Docker, Cloud Run, etc.)

- Build the image locally (PowerShell):

```powershell
docker build -t diabetes-app:latest .
docker run -p 5000:5000 diabetes-app:latest
```

- For Google Cloud Run, push the image to a registry and deploy Cloud Run service.

Notes
- The app reads model `.pkl` files from the `models/` folder; ensure these files are included in whatever artifact you deploy.
- The Flask app binds to the port defined by `PORT` (default 5000) so platform-provided ports will work.


### License
MIT (feel free to change as needed)

### Acknowledgements
- Dataset: Pima Indians Diabetes dataset
- Scikit-learn for ML models 