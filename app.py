import json

import matplotlib.pyplot as plt
import pandas as pd
import shap
import streamlit as st
from xgboost import XGBClassifier

st.set_page_config(page_title='Readmission Risk', page_icon='🏥')


# ---------- 1. Load the model (once) ----------
@st.cache_resource
def load_model():
    model = XGBClassifier()
    model.load_model('model.json')
    with open('config.json') as f:
        config = json.load(f)
    explainer = shap.TreeExplainer(model)
    return model, config, explainer


model, config, explainer = load_model()
columns = config['columns']

# ---------- 2. Options shown to the user ----------
AGES = ['0-10', '10-20', '20-30', '30-40', '40-50',
        '50-60', '60-70', '70-80', '80-90', '90-100']

DISCHARGE = {
    'Home': '1',
    'Transferred to another hospital': '2',
    'Skilled nursing facility': '3',
    'Other inpatient care institution': '5',
    'Home with home health service': '6',
    'Rehab facility': '22',
}

DIAGNOSES = ['Circulatory', 'Respiratory', 'Digestive', 'Diabetes', 'Injury',
             'Musculoskeletal', 'Genitourinary', 'Neoplasms', 'Other']

MED_STATUS = ['No', 'Steady', 'Up', 'Down']

OTHER_MEDS = ['repaglinide', 'glimepiride', 'glipizide',
              'glyburide', 'pioglitazone', 'rosiglitazone']

# ---------- 3. Page header ----------
st.title('🏥 30-Day Readmission Risk')
st.write('Estimates whether a diabetic patient is at high risk of returning '
         'to the hospital within 30 days of discharge.')

# ---------- 4. Patient inputs ----------
st.header('Patient information')
col1, col2 = st.columns(2)

with col1:
    age = st.selectbox('Age group', AGES, index=7)
    gender = st.radio('Gender', ['Female', 'Male'], horizontal=True)
    time_in_hospital = st.slider('Days in hospital', 1, 14, 4)
    num_medications = st.slider('Number of medications', 1, 80, 15)
    num_lab_procedures = st.slider('Number of lab procedures', 1, 130, 43)
    number_diagnoses = st.slider('Number of diagnoses', 1, 16, 7)

with col2:
    number_inpatient = st.number_input('Inpatient visits (past year)', 0, 20, 0)
    number_emergency = st.number_input('Emergency visits (past year)', 0, 40, 0)
    number_outpatient = st.number_input('Outpatient visits (past year)', 0, 40, 0)
    discharge = st.selectbox('Discharged to', list(DISCHARGE))
    diagnosis = st.selectbox('Primary diagnosis', DIAGNOSES)
    insulin = st.selectbox('Insulin', MED_STATUS, index=1)
    metformin = st.selectbox('Metformin', MED_STATUS)


# ---------- 5. Turn inputs into one row the model understands ----------
def build_row():
    row = pd.DataFrame(0.0, index=[0], columns=columns)

    meds = [insulin, metformin]
    meds_used = sum(m != 'No' for m in meds)
    med_changes = sum(m in ['Up', 'Down'] for m in meds)

    numbers = {
        'age_num': int(age.split('-')[0]) + 5,
        'time_in_hospital': time_in_hospital,
        'num_lab_procedures': num_lab_procedures,
        'num_procedures': 1,
        'num_medications': num_medications,
        'number_outpatient': number_outpatient,
        'number_emergency': number_emergency,
        'number_inpatient': number_inpatient,
        'number_diagnoses': number_diagnoses,
        'total_visits': number_inpatient + number_emergency + number_outpatient,
        'num_meds_used': meds_used,
        'num_med_changes': med_changes,
    }
    for name, value in numbers.items():
        row[name] = value

    categories = {
        'gender': gender,
        'admission_type_id': '1',
        'admission_source_id': '7',
        'discharge_disposition_id': DISCHARGE[discharge],
        'medical_specialty': 'Unknown',
        'max_glu_serum': 'None',
        'A1Cresult': 'None',
        'insulin': insulin,
        'metformin': metformin,
        'change': 'Ch' if med_changes > 0 else 'No',
        'diabetesMed': 'Yes' if meds_used > 0 else 'No',
        'diag_1_group': diagnosis,
        'diag_2_group': 'Other',
        'diag_3_group': 'Other',
    }
    for med in OTHER_MEDS:
        categories[med] = 'No'

    for name, value in categories.items():
        column = f'{name}_{value}'
        if column in row.columns:
            row[column] = 1.0

    return row


# ---------- 6. Predict and explain ----------
if st.button('Predict risk', type='primary'):
    X = build_row()
    score = float(model.predict_proba(X)[0, 1])

    if score >= config['t10']:
        st.error('🔴 **High risk**: in the top 10% of patients. Follow-up strongly recommended.')
    elif score >= config['t20']:
        st.warning('🟠 **Elevated risk**: in the top 20% of patients. Follow-up recommended.')
    else:
        st.success('🟢 **Normal risk**')

    st.subheader('Why?')
    st.caption('Red bars increase the risk, blue bars decrease it.')
    shap_values = explainer(X)
    shap.plots.waterfall(shap_values[0], max_display=10, show=False)
    st.pyplot(plt.gcf())
    plt.close()

# ---------- 7. About ----------
st.divider()
st.markdown(
    '**About the model:** XGBoost trained on ~70,000 diabetic patients from 130 US hospitals. '
    'Following up with the top 20% highest-risk patients catches **39% of readmissions**, '
    'about **2× better than random selection**.'
)
st.caption('Educational project. Not for clinical use.')
