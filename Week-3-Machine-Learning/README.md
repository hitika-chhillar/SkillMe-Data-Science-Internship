# InsightHub – Titanic Survival Prediction & Interactive Dashboard

## Project Overview
InsightHub is an interactive data intelligence and machine learning dashboard developed as part of my SkillMe Data Science Internship.

The project uses the Titanic dataset to explore passenger information, clean and prepare data, train machine learning models, and predict passenger survival through an interactive Streamlit dashboard.

## Project Journey

### Week 1 – Exploratory Data Analysis (EDA)
- Explored the Titanic dataset using Pandas and NumPy.
- Analyzed missing values and passenger information.
- Studied survival patterns based on gender and passenger class.
- Created visualizations for age distribution and survival rate by class.

### Week 2 – Data Cleaning & Feature Engineering
- Handled missing values.
- Prepared the dataset for machine learning.
- Created new features such as `family_size` and `is_alone`.
- Applied one-hot encoding to categorical variables.

### Week 3 – Machine Learning Model Training
Implemented and evaluated two machine learning models:
- Logistic Regression
- Random Forest Classifier

#### Model Performance

| Model | Accuracy | Precision | Recall |
|---|---:|---:|---:|
| Logistic Regression | 80.45% | 78.33% | 68.12% |
| Random Forest | 78.77% | 79.25% | 60.87% |

Logistic Regression performed better overall on the test dataset and was selected as the final model.

The trained model was saved using Joblib and reloaded for prediction verification.

### Week 4 – Interactive Streamlit Dashboard
Developed an interactive dashboard using Streamlit with the following features:

- Interactive passenger input widgets.
- Live Titanic survival predictions.
- Predicted survival probability.
- Exploratory data analysis charts.
- Model performance comparison.
- Random Forest feature importance visualization.

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Streamlit
- Joblib
- Jupyter Notebook

## Project Structure

```text
Week-3-Machine-Learning/
│
├── Charts/
│   ├── feature_importance.png
│   ├── logistic_regression_confusion_matrix.png
│   ├── model_comparison.png
│   ├── random_forest_confusion_matrix.png
│   ├── survival_rate_by_class.png
│   └── passenger_age_distribution.png
│
├── Data/
│   └── titanic_clean.csv
│
├── Models/
│   └── best_titanic_model.pkl
│
├── Notebook/
│   └── SkillMe_Week3_Machine_Learning.ipynb
│
├── app.py
├── requirements.txt
└── README.md
```

## How to Run the Dashboard

### 1. Clone the Repository

```bash
git clone https://github.com/hitika-chhillar/SkillMe-Data-Science-Internship.git
```

### 2. Navigate to the Project Folder

```bash
cd SkillMe-Data-Science-Internship/Week-3-Machine-Learning
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run Streamlit

```bash
streamlit run app.py
```

The dashboard will open in your browser.

## Learning Outcomes
- Exploratory Data Analysis
- Data Cleaning and Feature Engineering
- Machine Learning Model Training and Evaluation
- Model Saving and Loading
- Interactive Dashboard Development using Streamlit
- Building an end-to-end data science project

## Internship
Developed as part of the SkillMe Remote Data Science Internship.
