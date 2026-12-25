# Week 3 – Machine Learning Model Training

  This project focuses on building and evaluating machine learning models to predict Titanic passenger survival using Python and Scikit-learn.

  ## Models Implemented
  - Logistic Regression
  - Random Forest Classifier

  ## Evaluation Metrics
  - Accuracy
  - Precision
  - Recall
  - Confusion Matrix

  ## Results

  | Model | Accuracy | Precision | Recall |
  |---|---:|---:|---:|
  | Logistic Regression | 80.45% | 78.33% | 68.12% |
  | Random Forest | 78.77% | 79.25% | 60.87% |

  Logistic Regression performed better overall on this test dataset and was selected as the final model.

  ## Feature Importance
  Feature importance was analyzed using the Random Forest model.

  ## Model Saving
  The selected Logistic Regression model was saved using Joblib and reloaded successfully for prediction verification.

  ## Tools & Libraries
  Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Joblib, Jupyter Notebook

  ## Project Structure
  - `Data/` – Cleaned Titanic dataset
  - `Notebook/` – Machine learning notebook
  - `Charts/` – Evaluation and feature importance charts
  - `Models/` – Saved trained model
