
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load the medical appointment dataset
df = pd.read_csv("dataset/Medical_appointment_data.csv")
# Missing Value Analysis
print("\n========== MISSING VALUE ANALYSIS ==========")

missing_values = df.isnull().sum()

print(missing_values)

print("\nTotal Missing Values:", df.isnull().sum().sum())
# Display basic dataset information
print("MEDICAL APPOINTMENT PREDICTION PROJECT")
print("--------------------------------------")

print("\nFirst 5 Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

# STEP 3: EXPLORATORY DATA ANALYSIS

print("\n========== EXPLORATORY DATA ANALYSIS ==========")

# 1. Check duplicate records
print("\nDuplicate Records:")
print(df.duplicated().sum())

# 2. Check appointment attendance
print("\nNo-Show Distribution:")
print(df["no_show"].value_counts())

# 3. Check percentage distribution
print("\nNo-Show Percentage:")
print(df["no_show"].value_counts(normalize=True) * 100)

# 4. Statistical summary
print("\nStatistical Summary:")
print(df.describe(include="all").T)
# 5. Data Visualization

print("\n========== DATA VISUALIZATION ==========")

# Appointment Attendance Distribution
plt.figure(figsize=(8, 5))

sns.countplot(data=df, x="no_show")

plt.title("Medical Appointment No-Show Distribution")
plt.xlabel("No-Show")
plt.ylabel("Number of Patients")

plt.tight_layout()
plt.savefig("graphs/no_show_distribution.png", dpi=300)
plt.show()


print("\nNo-Show Analysis by Age")

# Create age groups
df["age_group"] = pd.cut(
    df["age"],
    bins=[-1, 17, 29, 44, 59, 74, 120],
    labels=["0-17", "18-29", "30-44",
            "45-59", "60-74", "75+"]
)

# Convert no-show into numerical values
df["no_show_flag"] = (df["no_show"] == "yes").astype(int)

# Calculate no-show percentage
age_analysis = df.groupby(
    "age_group", observed=False
)["no_show_flag"].mean() * 100

print(age_analysis)

# Plot graph
plt.figure(figsize=(9, 5))

sns.barplot(x=age_analysis.index, y=age_analysis.values)

plt.title("No-Show Percentage by Age Group")
plt.xlabel("Age Group")
plt.ylabel("No-Show Percentage (%)")

plt.tight_layout()
plt.savefig("graphs/age_group_analysis.png", dpi=300)
plt.show()
# SMS Reminder Analysis

print("\n========== SMS REMINDER ANALYSIS ==========")

sms_analysis = df.groupby("SMS_received")["no_show_flag"].mean() * 100

print("\nNo-Show Percentage by SMS Reminder:")
print(sms_analysis)

# Plot graph
plt.figure(figsize=(8, 5))

sns.barplot(
    x=sms_analysis.index.astype(str),
    y=sms_analysis.values
)

plt.title("Impact of SMS Reminders on Appointment No-Shows")
plt.xlabel("SMS Received (0 = No, 1 = Yes)")
plt.ylabel("No-Show Percentage (%)")

plt.tight_layout()
plt.savefig("graphs/sms_reminder_analysis.png", dpi=300)
plt.show()
# DATA CLEANING

print("\n========== DATA CLEANING ==========")

# Fill missing numerical values
df["age"] = df["age"].fillna(df["age"].median())
# Recreate age groups after filling missing ages
df["age_group"] = pd.cut(
    df["age"],
    bins=[-1, 17, 29, 44, 59, 74, float("inf")],
    labels=["0-17", "18-29", "30-44", "45-59", "60-74", "75+"]
)
# Fill missing categorical values
df["specialty"] = df["specialty"].fillna("Unknown")
df["disability"] = df["disability"].fillna("Unknown")
df["place"] = df["place"].fillna("Unknown")

#print("\nColumns with Remaining Missing Values:")
# Check remaining missing values
print("\nColumns with Remaining Missing Values:")
print(df.isnull().sum()[df.isnull().sum() > 0])
print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

print("\nTotal Missing Values After Cleaning:", df.isnull().sum().sum())
# Save cleaned dataset
df.to_csv("dataset/Medical_appointment_cleaned.csv", index=False)
print("\nRemaining Missing Values by Column:")
print(df.isnull().sum()[df.isnull().sum() > 0])
print("\nCleaned dataset saved successfully!")
# =====================================
# STAGE 3: DATA PREPROCESSING
# =====================================

from sklearn.preprocessing import LabelEncoder

print("\n========== DATA PREPROCESSING ==========")

# Create a copy of cleaned dataset
ml_df = df.copy()

# Convert categorical columns into numerical values
encoder = LabelEncoder()

for column in ml_df.select_dtypes(include="object").columns:
    ml_df[column] = encoder.fit_transform(ml_df[column].astype(str))

print("\nCategorical columns converted successfully!")

print("\nProcessed Dataset:")
print(ml_df.head())

print("\nDataset Shape:", ml_df.shape)


# ==========================================
# STAGE 4: MACHINE LEARNING MODEL DEVELOPMENT
# ==========================================

print("\n========== MODEL DEVELOPMENT ==========")

# Check available columns
print("\nAvailable Features:")
print(ml_df.columns.tolist())

# Check target variable distribution
print("\nTarget Variable Distribution:")
print(ml_df["no_show_flag"].value_counts())

print("\nTarget Variable Percentage:")
print(ml_df["no_show_flag"].value_counts(normalize=True) * 100)

# ==========================================
# STEP 4.2: FEATURE AND TARGET SEPARATION
# ==========================================

from sklearn.model_selection import train_test_split

# Separate independent and dependent variables

# Separate independent and dependent variables
X = ml_df.drop(["no_show_flag", "no_show"], axis=1)
y = ml_df["no_show_flag"]
print("\nChecking Feature Columns:")
print(X.columns.tolist())

print("\nChecking Target Distribution:")
print(y.value_counts())
# Convert remaining categorical columns into numerical columns
X = pd.get_dummies(X, drop_first=False, dtype=int)

print("\nRemaining categorical columns:")
print(X.select_dtypes(include=["object", "category"]).columns.tolist())

print("\nFeature Shape:", X.shape)
print("Target Shape:", y.shape)

print("\nFeature Shape:", X.shape)
print("Target Shape:", y.shape)

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)
# Handle remaining missing values
from sklearn.impute import SimpleImputer

imputer = SimpleImputer(strategy="median")

X_train = imputer.fit_transform(X_train)
X_test = imputer.transform(X_test)

print("\nMissing Values Handled Successfully!")
print("\nTraining and Testing Split Completed!")
print("Training Features:", X_train.shape)
print("Testing Features:", X_test.shape)
print("Training Target:", y_train.shape)
print("Testing Target:", y_test.shape)

# ==========================================
# STEP 2: MODEL TRAINING - LOGISTIC REGRESSION
# ==========================================

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

print("\n========== MODEL TRAINING ==========")

# Create Logistic Regression model
log_model = LogisticRegression(
    max_iter=1000,
    class_weight='balanced'
)

# Train the model
log_model.fit(X_train, y_train)

print("Logistic Regression Model Trained Successfully!")

# Make predictions
y_pred = log_model.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))