# 🏥 30-Day Hospital Readmission Prediction

Predicting which diabetic patients are at high risk of returning to the hospital within 30 days of discharge, so hospitals can focus follow-up care where it matters most.

**🌐 [Live App](https://ibrahim-diabetes-readmission.streamlit.app/)** · **📓 [Notebook](hospital_readmission.ipynb)**

![App](app.png)

---

## 📌 Problem
Early readmissions are costly for hospitals and often signal gaps in care. A hospital can only follow up with a limited number of patients after discharge. **Which patients should they call?**

## 📊 Data
[Diabetes 130-US Hospitals (1999–2008)](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008), UCI Machine Learning Repository: 101,766 encounters, 50 features.

## 🔧 Approach
1. **Cleaning:** handled hidden missing values (`?` and a `"None"` trap in lab results), dropped columns with 97% missing values, and removed patients who died or went to hospice.
2. **Preventing data leakage:** kept only the **first encounter per patient** (101K encounters → 70K patients), so the same patient never appears in both train and test sets.
3. **Feature engineering:** grouped 695 ICD-9 diagnosis codes into 9 clinical categories, created features such as total prior visits and medication changes, and one-hot encoded categorical columns (126 features).
4. **Modeling:** Logistic Regression, Random Forest and XGBoost with class weighting (only 9% of patients are readmitted).
5. **Interpretation:** SHAP for global and per-patient explanations.
6. **Deployment:** Streamlit app showing risk tiers and the reasons behind each prediction.

## 📈 Results
| Model | Recall | Precision | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| Baseline (always "No") | 0.00 | – | 0.50 | 0.09 |
| Logistic Regression | 0.51 | 0.135 | 0.647 | 0.166 |
| Random Forest | 0.49 | 0.146 | 0.645 | 0.171 |
| **XGBoost** | **0.53** | **0.146** | **0.652** | **0.179** |

5-fold cross-validation showed all three models are statistically equivalent (ROC-AUC 0.646–0.651 ± 0.005), so **the limit is in the data, not the algorithm**. This matches published results on this dataset.

## 💰 Business Impact
| Follow up with | Random selection catches | Model catches | Lift |
|---|---|---|---|
| Top 10% highest-risk | 126 | **294** | **2.3×** |
| Top 20% highest-risk | 251 | **488** | **1.9×** |
| Top 30% highest-risk | 377 | **626** | **1.7×** |

> **By following up with the top 20% highest-risk patients, a hospital catches nearly 2× more readmissions with the same effort.**

## 🔍 Key Insights
![SHAP](shap_beeswarm.png)

- **Discharge destination** is the strongest factor: patients sent to a skilled nursing facility or rehab instead of home are at higher risk. The EDA did not reveal this; the model found it.
- **Prior hospitalizations:** patients with 5+ previous inpatient visits have a 35% readmission rate vs. 8% for those with none.
- **Age** and **length of stay** also increase risk.

## ⚠️ Limitations
- Key drivers of readmission (medication adherence, social support, follow-up care) are not in the dataset.
- Because of class weighting, predicted probabilities are not calibrated. The app therefore shows **risk tiers** (top 10% / top 20%) instead of raw percentages.
- Data is from US hospitals (1999–2008) and may not reflect current or Saudi clinical practice.
- SHAP shows correlation, not causation.

## 🛠️ Tech Stack
Python · Pandas · Scikit-learn · XGBoost · SHAP · Matplotlib · Seaborn · Streamlit

## 🚀 Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

---
*Educational project. Not for clinical use.*
