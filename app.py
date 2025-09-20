import streamlit as st
import pickle
import pandas as pd
import numpy as np

# Load the trained logistic regression model and scaler
try:
    with open('logistic_regression_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
except FileNotFoundError:
    st.error("Model or scaler file not found. Please ensure 'logistic_regression_model.pkl' and 'scaler.pkl' are in the correct directory.")
    st.stop()


st.title('Bank Customer Churn Prediction')

st.write("""
This application predicts whether a bank customer is likely to churn based on their characteristics.
Please enter the customer details below:
""")

# Create input fields for features
customer_id = st.number_input('Customer ID', min_value=0, step=1)
credit_score = st.number_input('Credit Score', min_value=0, max_value=1000, value=650)
country = st.selectbox('Country', ['France', 'Germany', 'Spain'])
gender = st.selectbox('Gender', ['Female', 'Male'])
age = st.number_input('Age', min_value=18, max_value=100, value=40)
tenure = st.number_input('Tenure (years)', min_value=0, max_value=10, value=5)
balance = st.number_input('Balance', min_value=0.0, value=50000.0)
products_number = st.number_input('Number of Products', min_value=1, max_value=4, value=1)
credit_card = st.selectbox('Has Credit Card?', [0, 1], format_func=lambda x: 'Yes' if x == 1 else 'No')
active_member = st.selectbox('Is Active Member?', [0, 1], format_func=lambda x: 'Yes' if x == 1 else 'No')
estimated_salary = st.number_input('Estimated Salary', min_value=0.0, value=100000.0)

# Create a button to trigger prediction
if st.button('Predict Churn'):
    # Create a DataFrame from input values
    input_data = pd.DataFrame([[customer_id, credit_score, country, gender, age, tenure, balance,
                                products_number, credit_card, active_member, estimated_salary]],
                              columns=['customer_id', 'credit_score', 'country', 'gender', 'age',
                                       'tenure', 'balance', 'products_number', 'credit_card',
                                       'active_member', 'estimated_salary'])

    # Handle categorical features using one-hot encoding
    input_data = pd.get_dummies(input_data, columns=['country', 'gender'], drop_first=True)

    # Ensure all columns from training data are present and in the same order
    # This is a crucial step to match the columns used during model training
    # We need to know the exact columns from the training data after one-hot encoding
    # For now, let's assume the columns are in a specific order based on the training notebook.
    # In a real application, you would save the list of columns during training.

    # Based on the training notebook, the columns after one-hot encoding and scaling were:
    # 'customer_id', 'credit_score', 'age', 'tenure', 'balance', 'products_number', 'credit_card', 'active_member', 'estimated_salary', 'country_Germany', 'country_Spain', 'gender_Male'
    # We need to make sure the input_data DataFrame has these columns in this order.

    # Let's manually create the expected columns after one-hot encoding and dropping the first
    expected_columns = ['customer_id', 'credit_score', 'age', 'tenure', 'balance', 'products_number',
                        'credit_card', 'active_member', 'estimated_salary', 'country_Germany',
                        'country_Spain', 'gender_Male']

    # Add missing columns with default value 0 (for countries/genders not selected)
    for col in expected_columns:
        if col not in input_data.columns:
            input_data[col] = 0

    # Reorder columns to match the training data
    input_data = input_data[expected_columns]


    # Separate customer_id as it's not scaled
    customer_id_col = input_data['customer_id']
    input_data_scaled = input_data.drop('customer_id', axis=1)

    # Apply the scaler to the numerical features (excluding customer_id)
    numerical_cols = ['credit_score', 'age', 'tenure', 'balance', 'products_number', 'estimated_salary']
    input_data_scaled[numerical_cols] = scaler.transform(input_data_scaled[numerical_cols])

    # Re-add customer_id
    input_data_processed = pd.concat([customer_id_col, input_data_scaled], axis=1)


    # Make prediction
    prediction = model.predict(input_data_processed)
    prediction_proba = model.predict_proba(input_data_processed)[:, 1]

    # Display the prediction
    st.subheader('Prediction Result:')
    if prediction[0] == 1:
        st.error(f'The customer is likely to churn. (Probability: {prediction_proba[0]:.4f})')
    else:
        st.success(f'The customer is unlikely to churn. (Probability: {prediction_proba[0]:.4f})')

st.subheader('Feature Explanation:')
st.write("""
- **Customer ID:** Unique identifier for the customer.
- **Credit Score:** A numerical value representing the customer's creditworthiness.
- **Country:** The country the customer resides in (France, Germany, or Spain).
- **Gender:** The customer's gender (Female or Male).
- **Age:** The customer's age.
- **Tenure:** The number of years the customer has been with the bank.
- **Balance:** The customer's account balance.
- **Number of Products:** The number of bank products the customer uses.
- **Has Credit Card?:** Whether the customer has a credit card (1 for Yes, 0 for No).
- **Is Active Member?:** Whether the customer is an active member (1 for Yes, 0 for No).
- **Estimated Salary:** The customer's estimated salary.
""")
