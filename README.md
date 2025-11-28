# Diabetes Prediction System 

AI-based disease risk prediction using medical features.

# Features
- Random Forest Classifier
- ROC-AUC evaluation
- Feature Importance visualization
- GridSearchCV hyperparameter tuning
- Streamlit App for real-time predictions


# Tech Stack
- Python, Pandas, NumPy
- Scikit-learn
- Streamlit
- Joblib

# Model Performance
| Metric | Score |
|--------|------|
| Accuracy | ~85–90% |
| ROC-AUC | ~0.90–0.93 |


# Results
Charts saved inside /outputs  
✔ ROC Curve  
✔ Feature Importance  


# Run Locally

```bash
pip install -r requirements.txt
python model_train.py
streamlit run app.py