"""
app.py — Streamlit web application for Tourism Wellness Package prediction.
Loads the trained sklearn Pipeline from the Hugging Face model hub and
provides an interactive UI for customer purchase prediction.
"""
import os
import streamlit as st
import pandas as pd
import joblib
from huggingface_hub import hf_hub_download

HF_MODEL_REPO = os.environ.get('HF_MODEL_REPO', '<YOUR_HF_USERNAME>/tourism-package-model')

# ── Load Model ────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner='Loading prediction model...')
def load_model():
    model_path = hf_hub_download(
        repo_id=HF_MODEL_REPO,
        filename='best_model.joblib',
    )
    return joblib.load(model_path)

model = load_model()

# ── Page Configuration ────────────────────────────────────────────────────────
st.set_page_config(
    page_title='Tourism Package Predictor',
    page_icon='✈️',
    layout='wide'
)

st.title('✈️ Wellness Tourism Package — Purchase Predictor')
st.markdown(
    'Fill in the customer details below to predict whether they are likely '
    'to purchase the **Wellness Tourism Package**.'
)
st.divider()

# ── Input Form ────────────────────────────────────────────────────────────────
with st.form('prediction_form'):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader('Customer Profile')
        age                = st.number_input('Age', 18, 100, 35)
        gender             = st.selectbox('Gender', ['Male', 'Female'])
        marital_status     = st.selectbox('Marital Status', ['Single', 'Married', 'Divorced'])
        occupation         = st.selectbox('Occupation', ['Salaried', 'Free Lancer', 'Small Business Owner'])
        designation        = st.selectbox('Designation', ['Executive', 'Manager', 'Senior Manager', 'AVP', 'VP'])
        monthly_income     = st.number_input('Monthly Income (₹)', 5000, 100000, 20000, step=1000)
        city_tier          = st.selectbox('City Tier', [1, 2, 3])

    with col2:
        st.subheader('Sales Interaction')
        type_of_contact        = st.selectbox('Type of Contact', ['Self Enquiry', 'Company Invited'])
        product_pitched        = st.selectbox('Product Pitched', ['Basic', 'Standard', 'Deluxe', 'Super Deluxe', 'King'])
        duration_of_pitch      = st.number_input('Duration of Pitch (min)', 1, 60, 15)
        number_of_followups    = st.number_input('Number of Followups', 1, 10, 3)
        pitch_satisfaction     = st.slider('Pitch Satisfaction Score', 1, 5, 3)

    with col3:
        st.subheader('Travel Preferences')
        number_of_person_visiting    = st.number_input('Persons Visiting', 1, 10, 2)
        preferred_property_star      = st.selectbox('Preferred Property Stars', [3, 4, 5])
        number_of_trips              = st.number_input('Annual Trips', 1, 20, 3)
        passport                     = st.selectbox('Has Passport?', [0, 1], format_func=lambda x: 'Yes' if x else 'No')
        own_car                      = st.selectbox('Owns a Car?', [0, 1], format_func=lambda x: 'Yes' if x else 'No')
        number_of_children_visiting  = st.number_input('Children Visiting (< 5 yrs)', 0, 5, 0)

    submitted = st.form_submit_button('🔮  Predict Purchase', use_container_width=True, type='primary')

# ── Prediction ────────────────────────────────────────────────────────────────
if submitted:
    input_df = pd.DataFrame([{
        'Age':                       age,
        'TypeofContact':             type_of_contact,
        'CityTier':                  city_tier,
        'DurationOfPitch':           duration_of_pitch,
        'Occupation':                occupation,
        'Gender':                    gender,
        'NumberOfPersonVisiting':    number_of_person_visiting,
        'NumberOfFollowups':         number_of_followups,
        'ProductPitched':            product_pitched,
        'PreferredPropertyStar':     preferred_property_star,
        'MaritalStatus':             marital_status,
        'NumberOfTrips':             number_of_trips,
        'Passport':                  passport,
        'PitchSatisfactionScore':    pitch_satisfaction,
        'OwnCar':                    own_car,
        'NumberOfChildrenVisiting':  number_of_children_visiting,
        'Designation':               designation,
        'MonthlyIncome':             monthly_income,
    }])

    prediction  = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    st.divider()
    result_col, metric_col = st.columns([2, 1])
    with result_col:
        if prediction == 1:
            st.success('✅  This customer is **LIKELY to purchase** the Wellness Tourism Package!')
        else:
            st.error('❌  This customer is **UNLIKELY to purchase** the Wellness Tourism Package.')
    with metric_col:
        st.metric('Purchase Probability', f'{probability:.1%}')

    # Show input summary
    with st.expander('📋  Input Summary'):
        st.dataframe(input_df.T.rename(columns={0: 'Value'}), use_container_width=True)
