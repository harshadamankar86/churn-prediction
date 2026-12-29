
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# Page Configuration
st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# Title
st.title("📊 Customer Churn Prediction System")
st.subheader("Machine Learning Project using Logistic Regression")

st.write("""
This application predicts whether a bank customer
will stay with the bank or leave.
""")

# Step 1: Upload Dataset
st.header("1. Upload Dataset")

uploaded_file = st.file_uploader(
    "Upload Customer Churn CSV File",
    type=["csv"]
)

if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.success("Dataset Uploaded Successfully!")

    # Step 2: Dataset Overview
    st.header("2. Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Customers", df.shape[0])
    col2.metric("Total Columns", df.shape[1])
    col3.metric("Missing Values", int(df.isnull().sum().sum()))

    st.write("Dataset Preview")
    st.dataframe(df.head())

    st.write("Dataset Information")

    st.write(df.describe())

    st.write("Missing Values")
    st.write(df.isnull().sum())

    # Step 3: Data Cleaning
    st.header("3. Data Cleaning")

    df = df.drop_duplicates()

    df = df.fillna(df.mode().iloc[0])

    df = df.reset_index(drop=True)

    df = df.drop(
        ["RowNumber", "CustomerId", "Surname"],
        axis=1,
        errors="ignore"
    )

    st.success("Data Cleaning Completed!")

    st.write("Cleaned Dataset")
    st.dataframe(df.head())

    # Step 4: EDA
    st.header("4. Exploratory Data Analysis")

    st.subheader("Customer Churn Distribution")

    st.bar_chart(df["Exited"].value_counts())

    # Graph 1: Age Distribution
    st.subheader("Customer Age Distribution")

    fig1, ax1 = plt.subplots()

    sns.histplot(
        data=df,
        x="Age",
        bins=20,
        ax=ax1
    )

    ax1.set_title("Customer Age Distribution")

    st.pyplot(fig1)

    # Graph 2: Geography
    st.subheader("Customer Churn by Geography")

    fig2, ax2 = plt.subplots()

    sns.countplot(
        data=df,
        x="Geography",
        hue="Exited",
        ax=ax2
    )

    ax2.set_title("Customer Churn by Geography")

    st.pyplot(fig2)

    # Graph 3: Average Balance
    st.subheader("Average Customer Balance")

    avg = df["Balance"].mean()

    fig3, ax3 = plt.subplots()

    ax3.bar(["Average Balance"], [avg])

    ax3.set_title("Average Customer Balance")

    ax3.set_ylabel("Balance")

    st.pyplot(fig3)

    st.metric("Average Balance", f"{avg:.2f}")

    # Step 5: Encoding
    st.header("5. Data Encoding")

    le = LabelEncoder()

    for col in df.select_dtypes(include="object").columns:
        df[col] = le.fit_transform(df[col])

    st.success("Categorical Data Converted into Numeric Values")

    # Step 6: Separate X and Y
    X = df.drop("Exited", axis=1)

    y = df["Exited"]

    # Step 7: Train Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # Step 8: Feature Scaling
    sc = StandardScaler()

    X_train = sc.fit_transform(X_train)

    X_test = sc.transform(X_test)

    # Step 9: Logistic Regression
    st.header("6. Model Training")

    model = LogisticRegression()

    model.fit(X_train, y_train)

    st.success("Logistic Regression Model Trained Successfully!")

    # Step 10: Prediction
    y_pred = model.predict(X_test)

    st.header("7. Model Prediction")

    st.write("First 10 Predicted Values")

    st.write(y_pred[:10])

    # Step 11: Model Evaluation
    st.header("8. Model Evaluation")

    accuracy = accuracy_score(y_test, y_pred)

    st.metric(
        "Model Accuracy",
        f"{accuracy * 100:.2f}%"
    )

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(y_test, y_pred)

    fig4, ax4 = plt.subplots()

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        ax=ax4
    )

    ax4.set_xlabel("Predicted Values")

    ax4.set_ylabel("Actual Values")

    st.pyplot(fig4)

    st.subheader("Classification Report")

    report = classification_report(
        y_test,
        y_pred,
        output_dict=True
    )

    st.dataframe(pd.DataFrame(report).transpose())

    # Step 12: Prediction Graph
    st.header("9. Customer Churn Prediction Graph")

    fig5, ax5 = plt.subplots()

    sns.countplot(x=y_pred, ax=ax5)

    ax5.set_title("Customer Churn Prediction")

    ax5.set_xlabel("Exited (0 = Stayed, 1 = Left)")

    ax5.set_ylabel("Number of Customers")

    st.pyplot(fig5)

    # Step 13: Individual Customer Prediction
    st.header("10. Predict Individual Customer")

    st.write("Enter Customer Details Below")

    with st.form("customer_form"):

        credit_score = st.number_input(
            "Credit Score",
            min_value=300,
            max_value=900,
            value=650
        )

        geography = st.selectbox(
            "Geography",
            ["France", "Germany", "Spain"]
        )

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        age = st.number_input(
            "Age",
            min_value=18,
            max_value=100,
            value=35
        )

        tenure = st.number_input(
            "Tenure",
            min_value=0,
            max_value=10,
            value=5
        )

        balance = st.number_input(
            "Balance",
            min_value=0.0,
            value=50000.0
        )

        products = st.number_input(
            "Number of Products",
            min_value=1,
            max_value=4,
            value=1
        )

        credit_card = st.selectbox(
            "Has Credit Card",
            [1, 0]
        )

        active_member = st.selectbox(
            "Is Active Member",
            [1, 0]
        )

        salary = st.number_input(
            "Estimated Salary",
            min_value=0.0,
            value=50000.0
        )

        submit = st.form_submit_button(
            "Predict Customer Churn"
        )

    if submit:

        new_customer = pd.DataFrame(
            [[
                credit_score,
                geography,
                gender,
                age,
                tenure,
                balance,
                products,
                credit_card,
                active_member,
                salary
            ]],
            columns=[
                "CreditScore",
                "Geography",
                "Gender",
                "Age",
                "Tenure",
                "Balance",
                "NumOfProducts",
                "HasCrCard",
                "IsActiveMember",
                "EstimatedSalary"
            ]
        )

        # Encoding
        new_customer["Geography"] = (
            new_customer["Geography"].map(
                {"France": 0, "Germany": 1, "Spain": 2}
            )
        )

        new_customer["Gender"] = (
            new_customer["Gender"].map(
                {"Female": 0, "Male": 1}
            )
        )

        # Align input features with training features
        new_customer = new_customer.reindex(columns=X.columns)
        # Scaling
        new_customer_scaled = sc.transform(new_customer)

        # Prediction
        new_customer = new_customer.fillna(0)
        prediction = model.predict(new_customer_scaled)

        probability = model.predict_proba(
            new_customer_scaled
        )[0][1]

        if prediction[0] == 1:

            st.error("⚠️ Customer is likely to leave the bank!")

            st.write(
                f"Churn Probability: {probability * 100:.2f}%"
            )

        else:

            st.success("✅ Customer is likely to stay with the bank!")

            st.write(
                f"Churn Probability: {probability * 100:.2f}%"
            )

else:

    st.info("Please upload your Customer Churn CSV dataset to begin.")

