```python
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Customer Churn Prediction System")
st.subheader("Machine Learning Project using Logistic Regression")

st.write(
    "This application predicts whether a bank customer "
    "will stay with the bank or leave."
)


# --------------------------------------------------
# STEP 1: UPLOAD DATASET
# --------------------------------------------------

st.header("1. Upload Dataset")

uploaded_file = st.file_uploader(
    "Upload Customer Churn CSV File",
    type=["csv"]
)


if uploaded_file is not None:

    df = pd.read_csv(uploaded_file)

    st.success("Dataset Uploaded Successfully!")

    # --------------------------------------------------
    # STEP 2: DATASET OVERVIEW
    # --------------------------------------------------

    st.header("2. Dataset Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Customers", df.shape[0])

    col2.metric("Total Columns", df.shape[1])

    col3.metric(
        "Missing Values",
        int(df.isnull().sum().sum())
    )

    st.subheader("Dataset Preview")

    st.dataframe(df.head())

    st.subheader("Dataset Statistics")

    st.dataframe(df.describe())

    st.subheader("Missing Values")

    st.dataframe(df.isnull().sum())


    # --------------------------------------------------
    # STEP 3: DATA CLEANING
    # --------------------------------------------------

    st.header("3. Data Cleaning")

    df = df.drop_duplicates()

    df = df.reset_index(drop=True)

    df = df.drop(
        ["RowNumber", "CustomerId", "Surname"],
        axis=1,
        errors="ignore"
    )

    st.success("Duplicate and Unnecessary Columns Removed!")

    st.dataframe(df.head())


    # --------------------------------------------------
    # CHECK TARGET COLUMN
    # --------------------------------------------------

    if "Exited" not in df.columns:

        st.error(
            "Dataset must contain the 'Exited' target column."
        )

        st.stop()


    # --------------------------------------------------
    # STEP 4: EDA
    # --------------------------------------------------

    st.header("4. Exploratory Data Analysis")

    st.subheader("Customer Churn Distribution")

    churn_count = df["Exited"].value_counts()

    st.bar_chart(churn_count)


    # GRAPH 1: AGE DISTRIBUTION

    if "Age" in df.columns:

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

        plt.close(fig1)


    # GRAPH 2: CHURN BY GEOGRAPHY

    if "Geography" in df.columns:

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

        plt.close(fig2)


    # GRAPH 3: AVERAGE BALANCE

    if "Balance" in df.columns:

        st.subheader("Average Customer Balance")

        avg_balance = df["Balance"].mean()

        fig3, ax3 = plt.subplots()

        ax3.bar(
            ["Average Balance"],
            [avg_balance]
        )

        ax3.set_title("Average Customer Balance")

        ax3.set_ylabel("Balance")

        st.pyplot(fig3)

        plt.close(fig3)

        st.metric(
            "Average Customer Balance",
            f"{avg_balance:.2f}"
        )


    # --------------------------------------------------
    # STEP 5: PREPARE DATA
    # --------------------------------------------------

    st.header("5. Data Preprocessing")

    X = df.drop("Exited", axis=1)

    y = df["Exited"]

    # Identify categorical and numerical columns

    categorical_columns = X.select_dtypes(
        include=["object", "category"]
    ).columns.tolist()

    numerical_columns = X.select_dtypes(
        include=["number"]
    ).columns.tolist()


    # --------------------------------------------------
    # STEP 6: TRAIN TEST SPLIT
    # --------------------------------------------------

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )


    # --------------------------------------------------
    # STEP 7: PREPROCESSING PIPELINE
    # --------------------------------------------------

    numerical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore")
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                numerical_columns
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_columns
            )
        ]
    )


    # --------------------------------------------------
    # STEP 8: LOGISTIC REGRESSION
    # --------------------------------------------------

    st.header("6. Model Training")

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(max_iter=1000)
            )
        ]
    )

    model.fit(X_train, y_train)

    st.success(
        "Logistic Regression Model Trained Successfully!"
    )


    # --------------------------------------------------
    # STEP 9: PREDICTION
    # --------------------------------------------------

    y_pred = model.predict(X_test)

    st.header("7. Model Prediction")

    st.write("First 10 Predicted Values")

    st.write(y_pred[:10])


    # --------------------------------------------------
    # STEP 10: MODEL EVALUATION
    # --------------------------------------------------

    st.header("8. Model Evaluation")

    accuracy = accuracy_score(
        y_test,
        y_pred
    )

    st.metric(
        "Model Accuracy",
        f"{accuracy * 100:.2f}%"
    )


    # CONFUSION MATRIX

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(
        y_test,
        y_pred
    )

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

    plt.close(fig4)


    # CLASSIFICATION REPORT

    st.subheader("Classification Report")

    report = classification_report(
        y_test,
        y_pred,
        output_dict=True,
        zero_division=0
    )

    st.dataframe(
        pd.DataFrame(report).transpose()
    )


    # --------------------------------------------------
    # STEP 11: PREDICTION GRAPH
    # --------------------------------------------------

    st.header("9. Customer Churn Prediction Graph")

    fig5, ax5 = plt.subplots()

    sns.countplot(
        x=y_pred,
        ax=ax5
    )

    ax5.set_title("Customer Churn Prediction")

    ax5.set_xlabel(
        "Exited (0 = Stayed, 1 = Left)"
    )

    ax5.set_ylabel("Number of Customers")

    st.pyplot(fig5)

    plt.close(fig5)


    # --------------------------------------------------
    # STEP 12: INDIVIDUAL CUSTOMER PREDICTION
    # --------------------------------------------------

    st.header("10. Predict Individual Customer")

    st.write(
        "Enter customer details below to predict churn."
    )

    with st.form("customer_form"):

        customer_data = {}

        for col in X.columns:

            if col in categorical_columns:

                options = sorted(
                    df[col].dropna().astype(str).unique().tolist()
                )

                if not options:
                    options = ["Unknown"]

                customer_data[col] = st.selectbox(
                    col,
                    options
                )

            elif col in numerical_columns:

                default_value = float(
                    df[col].median()
                )

                customer_data[col] = st.number_input(
                    col,
                    value=default_value
                )

        submit = st.form_submit_button(
            "Predict Customer Churn"
        )


    # --------------------------------------------------
    # STEP 13: DISPLAY RESULT
    # --------------------------------------------------

    if submit:

        new_customer = pd.DataFrame(
            [customer_data],
            columns=X.columns
        )

        prediction = model.predict(
            new_customer
        )

        probability = model.predict_proba(
            new_customer
        )[0][1]

        if prediction[0] == 1:

            st.error(
                "⚠️ Customer is likely to leave the bank!"
            )

        else:

            st.success(
                "✅ Customer is likely to stay with the bank!"
            )

        st.metric(
            "Customer Churn Probability",
            f"{probability * 100:.2f}%"
        )


else:

    st.info(
        "Please upload your Customer Churn CSV dataset to begin."
    )
```
