# Model - for using performance with the predicition 

import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import mlflow
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.metrics import roc_curve
from sklearn.preprocessing import LabelEncoder

# Getting the arugments needed to avoid fixing the dataset path in code

parser = argparse.ArgumentParser()
parser.add_argument("--trainingdata", type=str, required=True, help='Dataset for training')
args = parser.parse_args()
mlflow.autolog()

# Loading the data from the folder
# Load the data I am working with and have look at a summary of it.
# Pandas gives me a function that will read the CSV files.
# I might need update the location of the dataset to the correct place I have saved it.


df = pd.read_csv(args.trainingdata)
print(df)

# Splitting the data
# Splitting the dataset into two parts, out inputs and expected outputs.
# I am keeping some data away from the machine learning model for testing later - testing it on data which has already been seen isn't fair!
# To help avoid this train_test_split I will choose the rows I specify at random - which will keep it fair.
# Picking out the columns I want to use as inputs
# Creating & Preparing the Columns, ensuring the required columns exist or create them if they are missing.

features_cols = [
  "gender",
  "age",
  "grade_level",
  "attendance_rate",
  "study_hours",
  "parental_education_level",
  "parental_involvement",
  "extracurricular_activities",
  "socioeconomic_status",
  "class_participation",
  "health_status",
  "access_to_learning_resources",
  "internet_access",
  "learning_style",
  "teacherstudent_relationship",
  "peer_influence",
  "motivation_level",
  "hours_of_sleep",
  "diet_quality",
  "transportation_mode",
  "school_type",
  "school_location",
  "homework_completion_rate",
  "reading_proficiency",
  "math_proficiency",
  "science_proficiency",
  "language_proficiency",
  "physical_activity_level",
  "screen_time",
  "bullying_incidents",
  "special_education_services",
  "counseling_services",
  "learning_disabilities",
  "behavioral_issues",
  "attendance_of_tutoring_sessions",
  "school_climate",
  "parental_employment_status",
  "household_size",
]


features = features_cols
target = "performance_score"   # target column I will be using 

X = df[features].values
Y = df[target].values

# Looking at how many rows that I have within the dataset

len(X)

# How many different types in each class

print(np.unique(Y, return_counts=True))

# Splitting the data and keeping some back for testing later

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2)
print("Train length", len(X_train))
print("Test length", len(X_test))

# Training the model
# Fitting the machine learning model that is going to use to our X and Y data.

model = DecisionTreeClassifier(max_depth=5, min_samples_leaf=5).fit(X_train, Y_train)

# Evaluating the model used
# Predictions based on X_test and Y_test

testPredictions = model.predict(X_test)
acc = np.average(testPredictions == Y_test)
print("Accuracy", acc)

# ROC Curve & AUC evaluate model performance across the threshold

Y_scores = model.predict_proba(X_test)

# Create a Plotter

fig = plt.figure(figsize=(6, 4))

# Setting the labels

plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')

# Plot the 50% line in the ROC Curve graph

plt.plot([0, 1], [0, 1], 'k--')

# Plot ROC curve from the different classes

for idx, className in enumerate(df['performance_score'].unique()):
	fpr, tpr, thresholds = roc_curve(Y_test == className, Y_scores[:,idx])
	seriesName = f"ROC for {className}"
	
	# Plot the FPR and TPR achieved by the model
	
	plt.plot(fpr, tpr, label=seriesName)
	
# Add a legend to the Graph

plt.legend()

# Compute the AUC for the models scores and the test 

auc = roc_auc_score(Y_test,Y_scores, multi_class='ovr')
print('AUC', auc)

# Log metric values manually to MLflow

mlflow.log_metric("accuracy", acc)
mlflow.log_metric("auc", auc)

# Save the trained model as an artifact

mlflow.sklearn.log_model(model, "performance_model")

