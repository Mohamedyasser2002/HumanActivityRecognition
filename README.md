#  Human Activity Recognition (HAR)

## Overview
This project focuses on Human Activity Recognition (HAR) using smartphone sensor signals and classical Machine Learning models.

The goal is to accurately classify human physical activities such as walking, sitting, and laying down based on extracted accelerometer features.

-------------------------------------

##  Problem Statement
Human Activity Recognition (HAR) systems are widely used in:

Healthcare monitoring

Fitness tracking

Smart devices

Elderly fall detection systems

IoT-based behavioral analysis

The objective is to:

Build a robust classification model capable of predicting a person's activity based on motion sensor signals.

--------------------------------------

## Dataset Features
The dataset includes:Top 12 Features

- tGravityAcc-energy()-X
- tGravityAcc-mean()-X
- tGravityAcc-max()-Y
- tGravityAcc-min()-X
- tGravityAcc-mean()-Y
- tGravityAcc-min()-Y
- tGravityAcc-max()-X
- angle(X,gravityMean)
- angle(Y,gravityMean)
- tBodyAccJerk-entropy()-X
- tBodyAcc-max()-X
- fBodyBodyAccJerkMag-entropy()

-------------------------------------
# Target
- LAYING
- WALKING
- WALKING_UPSTAIRS
- STANDING
- WALKING_DOWNSTAIRS
- SITTING

-------------------------------------

##  Project Workflow

1️⃣ Data Preprocessing

2️⃣ Exploratory Data Analysis (EDA)  

3️⃣ Feature Selection 
  - Using(ExtraTreesClassifier)
  - selected most important features
  - Compared performance between: Top 10 features & Top 12 features

4️⃣ Train/Test Split  

5️⃣ Model Training 

6️⃣ Model Evaluation  (Performance comparison between models)

7️⃣ Deployment 
 - The best-performing model was deployed using Streamlit to:
 - Input new feature values
 - Predict activity in real-time
 - Evaluate model performance interactively

--------------------------------------

##  Models Used

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier
- Hyperparameter tuning using GridSearchCV

--------------------------------------

## Evaluation Metrics

- Accuracy
- Classification Report 

