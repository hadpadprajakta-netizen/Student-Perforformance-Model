\# Student Performance Predictor



A machine learning project that predicts a student's \*\*Performance Index\*\* based on study habits and other factors, using a full preprocessing pipeline and a comparison of multiple regression models.



\## What it does



Given a student's:

\- Hours studied

\- Previous scores

\- Sleep hours

\- Sample question papers practiced

\- Whether they do extracurricular activities



The model predicts their \*\*Performance Index\*\* (a numeric score).



\## Dataset



\[Student Performance dataset](https://www.kaggle.com/) from Kaggle.



\## How it works



1\. \*\*Explore the data\*\* — checked distributions, missing values, and correlations between features using histograms and a correlation heatmap.

2\. \*\*Preprocessing pipeline\*\* — built with scikit-learn's `Pipeline` and `ColumnTransformer`:

&#x20;  - Numeric columns (Hours Studied, Previous Scores, Sleep Hours, Sample Question Papers Practiced): missing-value imputation (median), a power transform to make the data more normally distributed, then standard scaling.

&#x20;  - Categorical column (Extracurricular Activities): missing-value imputation (most frequent), then one-hot encoding.

3\. \*\*Train/test split\*\* — 80% training, 20% testing, so the final evaluation is on data the model never saw.

4\. \*\*Model comparison\*\* — trained and compared 6 different regression models:

&#x20;  - Linear Regression

&#x20;  - Ridge Regression

&#x20;  - Lasso Regression

&#x20;  - Decision Tree Regressor

&#x20;  - Random Forest Regressor

&#x20;  - Gradient Boosting Regressor

&#x20;  

&#x20;  Each model was scored on R² to find the best performer.

5\. \*\*Final model\*\* — Gradient Boosting Regressor performed best and was used for the final pipeline.

6\. \*\*Save the model\*\* — the trained model was saved with `pickle` for later reuse without retraining.



\## Results



The final model (Gradient Boosting Regressor) achieved on the test set:



| Metric | Score |

|---|---|

| R² Score | 0.988 |

| MAE | 1.64 |

| RMSE | 2.07 |



An R² of 0.988 means the model explains about 98.8% of the variation in students' performance scores based on the given features — a strong result for this dataset.



\## Tech used



\- Python

\- pandas, numpy

\- scikit-learn (`Pipeline`, `ColumnTransformer`, multiple regression models, evaluation metrics)

\- matplotlib, seaborn (data exploration/visualization)

\- pickle (model saving)



\## How to run it



This was built and run in Google Colab. To run it elsewhere:



```bash

pip install pandas numpy scikit-learn matplotlib seaborn

```



Then open `Proj1.ipynb` in Jupyter Notebook, JupyterLab, or Google Colab and run the cells in order. You'll need the Student Performance dataset CSV in the same environment (originally downloaded via the Kaggle API).



\## What I'd improve next



\- Add cross-validation instead of relying on a single train/test split

\- Tune hyperparameters (e.g. `n\_estimators`, learning rate) for the Gradient Boosting model instead of using defaults

\- Turn this into a small script/app (similar to my house price predictor project) instead of a notebook only

\- Add feature importance analysis to explain which factors matter most for student performance



