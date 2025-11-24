# Movie Rating Prediction (IMDb India Dataset)

This project predicts IMDb ratings of Indian movies based on metadata such as  
**genre**, **director**, **actors**, **release year**, and **votes** using Machine Learning.  
It is built using **Python 3.12** and follows a complete end-to-end Data Science workflow.

---

# 1. Project Clarification  
### How this project meets all internship requirements

This Movie Rating Prediction Project explores:

### ✔ Data Analysis (EDA)  
The notebook performs complete exploratory analysis to understand:
- Rating distribution  
- Popular genres  
- Votes vs Rating correlation  
- Influence of directors  
- Actor combinations  
- Outliers and trends  

### ✔ Preprocessing  
Performed in `preprocess.py` and in the notebook:
- Handling missing values  
- Standardizing text fields  
- Converting year & votes into numeric formats  
- Combining multiple actor columns  
- Cleaning duplicates & formatting  

### ✔ Feature Engineering  
Includes:
- Creating `actors` combined feature  
- One-Hot Encoding of genre, director, actors  
- Passing numeric + categorical features into a unified ML pipeline  

### ✔ Machine Learning Modeling  
A **Random Forest Regressor** is trained using:
- Train-Test Split  
- ColumnTransformer  
- Pipeline for automatic preprocessing  
- Model fitting & evaluation  

### ✔ Model Evaluation  
Metrics used:
- **RMSE (Root Mean Squared Error)**  
- **R² Score**

These metrics show how well the model predicts IMDb ratings.

### ✔ Prediction Capability  
The trained model can:
- Predict movie ratings on unseen test data  
- Predict movie ratings for custom user input samples  

### ✔ Notebook = Complete Workflow  
Everything is implemented in the notebook:
- EDA  
- Preprocessing  
- Feature Engineering  
- Model Training  
- Evaluation  
- Predictions  

This fully satisfies the stated project requirement.

---

# 2. Technologies Used

| Tool | Use |
|------|-----|
| **Python 3.12** | Programming language |
| **Pandas / NumPy** | Data cleaning & manipulation |
| **Matplotlib / Seaborn** | Visualization & EDA |
| **Scikit-Learn** | Machine learning pipeline & model |
| **Pickle** | Model exporting |

---

# 3. Project Structure

