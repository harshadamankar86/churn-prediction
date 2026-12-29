
# step 1 import library

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report


# step 2 insert data

df = pd.read_csv(r"C:\\Users\\Harshada Mankar\\Downloads\\Customer-Churn-Records.csv")
print(df)


# step 3 preprocessing (cleaning your dataset)

print(df.shape)
print(df.head())
print(df.tail())
df.info()
print(df.describe())
print(df.isnull().sum())

df = df.drop_duplicates()
df = df.fillna(df.mode().iloc[0])
df = df.reset_index(drop=True)

# remove unnecessary columns

df = df.drop(["RowNumber", "CustomerId", "Surname"], axis=1, errors="ignore")


# step 4 EDA

print(df["Exited"].value_counts())

# graph 1 - Histogram

sns.histplot(data=df, x="Age", bins=20)
plt.title("Customer Age Distribution")
plt.show()


# graph 2 - Bar Graph

sns.countplot(data=df, x="Geography", hue="Exited")
plt.title("Customer Churn by Geography")
plt.show()


# graph 3 - Average Balance

avg = df["Balance"].mean()

plt.bar(["Average Balance"], [avg])
plt.title("Average Customer Balance")
plt.ylabel("Balance")
plt.show()

print("Average Customer Balance:", avg)


# step 5 convert categorical data into numbers

le = LabelEncoder()

for col in df.select_dtypes(include="object").columns:
    df[col] = le.fit_transform(df[col])


# step 6 separate input and output

X = df.drop("Exited", axis=1)
y = df["Exited"]


# step 7 split training and testing data

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# step 8 feature scaling

sc = StandardScaler()

X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)


# step 9 apply Logistic Regression

model = LogisticRegression()

model.fit(X_train, y_train)


# step 10 prediction

y_pred = model.predict(X_test)

print("Predicted Values:")
print(y_pred[:10])


# step 11 model evaluation

accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy * 100, "%")

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("Classification Report:")
print(classification_report(y_test, y_pred))


# step 12 prediction graph

sns.countplot(x=y_pred)

plt.title("Customer Churn Prediction")
plt.xlabel("Exited (0 = Stayed, 1 = Left)")
plt.ylabel("Number of Customers")

plt.show()
