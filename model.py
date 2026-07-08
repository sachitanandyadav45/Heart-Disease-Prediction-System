# Data manipulation
import pandas as pd
import numpy as np


# Data visualization



# Logistic Regression model
from sklearn.linear_model import LogisticRegression

# Split dataset into training and testing sets
from sklearn.model_selection import train_test_split

# Feature scaling (Standardization)
from sklearn.preprocessing import StandardScaler

# Classification evaluation metrics
from sklearn.metrics import classification_report, confusion_matrix



df = pd.read_csv('Cardiovascular_Disease.csv')
df.head()

data=df[df.duplicated()]


df['age']=df['age']//365

data = df[
    (df['height'].between(150, 200)) &
    (df['weight'].between(45, 120)) &
    (df['ap_hi'].between(100, 200)) &
    (df['ap_lo'].between(50, 90))
]


# Remove the 'id' column
data = data.drop(columns='id')

def cardioPredict():
    feature=[ 'age', 'gender', 'height', 'weight', 'ap_hi', 'ap_lo',
       'cholesterol', 'gluc', 'smoke', 'alco', 'active']
    target='cardio'


    X=data[feature]
    Y=data[target]


    # Split the dataset into training and testing sets
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y,                 # Features (X) and target variable (Y)
        test_size=0.2,        # Use 20% of the data for testing and 80% for training
        random_state=42,      # Set a random seed for reproducible results
        stratify=Y            # Preserve the same class distribution in both training and testing sets
    )

    #(xi-mean)/sd

    scaler = StandardScaler()
    #fit_transform->feature training->fit(learning) transform(implement)
    #transform(implementation)->features testing
    X_train_scale = scaler.fit_transform(X_train)
    X_test_scale = scaler.transform(X_test)

    # Create a Logistic Regression model with custom parameters
    model = LogisticRegression(
        solver='liblinear',        # Optimization algorithm suitable for small datasets and binary classification
        class_weight='balanced',   # Automatically adjust class weights to handle imbalanced classes
        random_state=42            # Set a random seed for reproducible results
    )


    model.fit(X_train_scale,Y_train)


    # Testing / Prediction
    # y = b0 + b1*x1 + b2*x2 + ... + bn*xn

    Y_pred = model.predict(X_test_scale)


    # Generate the classification report (Precision, Recall, F1-score, and Accuracy)
    cr = classification_report(Y_test, Y_pred,output_dict=True)

    # Generate the confusion matrix to compare actual vs predicted classes
    cm = confusion_matrix(Y_test, Y_pred)

    return feature,target,scaler,model,Y_pred,cr,cm