import  pandas as pd 
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns



# Loading dataset

dataset = pd.read_csv('dataset.csv',header=0)


# Cleaning the dataset

dataset.columns = dataset.columns.str.strip()

# Sometimes the header is repeating itself,so i remove any row where the 'Temperature' column has the value 'Temperature'

dataset = dataset[dataset['Temperature'] != 'Temperature']

# Debugging: Print column names
print("Column names:")
print(dataset.columns.tolist())
print("\nFirst few rows:")
print(dataset.head())

# I drop any rows which are empty

dataset =   dataset.dropna()


# Converting the columns to numeric values

dataset['Temperature'] = pd.to_numeric(dataset['Temperature'])
dataset['RH'] = pd.to_numeric(dataset['RH'])
dataset['Ws'] = pd.to_numeric(dataset['Ws'])
dataset['Rain'] = pd.to_numeric(dataset['Rain'])


# Normalize the Classes column, inspect uniques and map to numeric labels
dataset['Classes'] = dataset['Classes'].astype(str).str.strip().str.lower()
print("Classes unique values:", dataset['Classes'].unique())

# Map 'fire' to 1 and 'not fire' to 0
dataset['result'] = dataset['Classes'].map({'fire': 1, 'not fire': 0})

# Debugging: show how many rows didn't map
missing = dataset['result'].isna().sum()
print("Unmapped rows in result:", missing)
if missing:
    print("Unmapped Classes examples:", dataset[dataset['result'].isna()]['Classes'].unique())
    # Drop rows that couldn't be mapped (or handle them differently if needed)
    dataset = dataset[~dataset['result'].isna()]

# Ensure result is integer dtype
dataset['result'] = dataset['result'].astype(int)

# I select the columns which will be my inputs and the target column

inputs = dataset[['Temperature', 'RH', 'Ws', 'Rain']]
target = dataset['result']




#We keep 20% of the data for testing and 80% for training
# random_state=42 just ensures we get the same split every time we run it.
input_train, input_test, target_train, target_test = train_test_split(inputs, target, test_size=0.2, random_state=42)


# Now i will create my Random Forest Classifier model

my_model = RandomForestClassifier()


# Training the model

my_model.fit(input_train, target_train)

my_predictions = my_model.predict(input_test)


final_score = accuracy_score(target_test, my_predictions)

print("My Model Accuracy is:")
print(final_score)



accuracy_percent = final_score * 100

# Top-Left: Correctly predicted "No Fire"
# Bottom-Right: Correctly predicted "Fire"
cm = confusion_matrix(target_test, my_predictions)

plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['No Fire', 'Fire'], yticklabels=['No Fire', 'Fire'])
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title(f'Confusion Matrix\nModel Accuracy: {accuracy_percent:.2f}%', fontsize=15)
plt.show()

# CHART 2: Feature Importance (The "Why" Chart)
# This shows which weather factor mattered the most.
# This answers: "Did the Heat cause the fire, or was it the Wind?"
importances = my_model.feature_importances_
feature_names = inputs.columns

plt.figure(figsize=(8, 4))
sns.barplot(x=feature_names, y=importances)
plt.title('Which Weather Factors Matter Most?')
plt.xlabel('Weather Factors')
plt.ylabel('Importance Score')
report = classification_report(target_test, my_predictions, target_names=['No Fire', 'Fire'])
print(report)
plt.show()


