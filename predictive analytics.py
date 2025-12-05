# Install required libraries
!pip install --quiet pandas numpy matplotlib seaborn scikit-learn

# Import libraries
import pandas as pd
#Dataset Setup
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# Create a sample dataset (simulated customer engagement data)
np.random.seed(42)
data = {
    'Customer_ID': range(1, 201),
    'Age': np.random.randint(18, 60, 200),
    'Visits_Per_Month': np.random.randint(1, 20, 200),
    'Avg_Spend': np.random.randint(100, 1000, 200),
    'Complaints_Made': np.random.randint(0, 5, 200),
    'Email_Opens': np.random.randint(1, 15, 200),
    'Social_Media_Engagement': np.random.randint(1, 10, 200),
    'Churn': np.random.choice([0, 1], 200, p=[0.7, 0.3])  # 1 = churned, 0 = active
}

df = pd.DataFrame(data)
df.head()
#Exploratory Data Analysis (EDA)
# Overview of data
print(df.describe())

# Visualize churn distribution
sns.countplot(x='Churn', data=df)
plt.title("Customer Churn Distribution")
plt.show()

# Check correlations
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title("Feature Correlation Heatmap")
plt.show()
#Feature Engineering & Model Building
# Features (X) and Target (y)
X = df.drop(['Customer_ID', 'Churn'], axis=1)
y = df['Churn']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
#Feature Importance
# Feature importance
importances = pd.Series(model.feature_importances_, index=X.columns)
importances.sort_values(ascending=False).plot(kind='bar', color='teal')
plt.title("Feature Importance for Customer Churn Prediction")
plt.ylabel("Importance Score")
plt.show()
#Predict for a New Customer
# Example: Predict for a new customer
new_customer = pd.DataFrame({
    'Age': [30],
    'Visits_Per_Month': [5],
    'Avg_Spend': [400],
    'Complaints_Made': [1],
    'Email_Opens': [7],
    'Social_Media_Engagement': [5]
})

prediction = model.predict(new_customer)[0]
print("Predicted Churn:", "Yes" if prediction == 1 else "No")


