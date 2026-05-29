import pandas as pd

# -----------------------------------
# Create Dataset
# -----------------------------------

data = {
    "Gender": ["Male","Female","Male","Male","Female","Male","Female","Male"],

    "Income": [5000,3000,4000,6000,3500,8000,4500,7000],

    "LoanAmount": [200,100,150,250,120,300,180,220],

    "Credit_History": [1,0,1,1,0,1,1,0],

    "Education": [
        "Graduate",
        "Not Graduate",
        "Graduate",
        "Graduate",
        "Not Graduate",
        "Graduate",
        "Graduate",
        "Not Graduate"
    ],

    "Loan_Status": [1,0,1,1,0,1,1,0]
}

df = pd.DataFrame(data)

print("Original Dataset")
print(df)

# -----------------------------------
# Encoding
# -----------------------------------

df["Gender"] = df["Gender"].map({
    "Male":1,
    "Female":0
})

df["Education"] = df["Education"].map({
    "Graduate":1,
    "Not Graduate":0
})

print("\nEncoded Dataset")
print(df)

# -----------------------------------
# Feature Selection
# -----------------------------------

X = df[[
    "Gender",
    "Income",
    "LoanAmount",
    "Credit_History",
    "Education"
]]

y = df["Loan_Status"]

# -----------------------------------
# Train Test Split
# -----------------------------------

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# -----------------------------------
# Scaling
# -----------------------------------

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)

X_test = scaler.transform(X_test)

# -----------------------------------
# Logistic Regression
# -----------------------------------

from sklearn.linear_model import LogisticRegression

model = LogisticRegression()

# -----------------------------------
# Cross Validation
# -----------------------------------

from sklearn.model_selection import cross_val_score

scores = cross_val_score(
    model,
    X_train,
    y_train,
    cv=3
)

print("\nCross Validation Scores")
print(scores)

print("\nAverage Cross Validation Score")
print(scores.mean())

# -----------------------------------
# Train Model
# -----------------------------------

model.fit(X_train, y_train)

# -----------------------------------
# Prediction
# -----------------------------------

prediction = model.predict(X_test)

print("\nPredictions")
print(prediction)

# -----------------------------------
# Accuracy
# -----------------------------------

from sklearn.metrics import accuracy_score

accuracy = accuracy_score(y_test, prediction)

print("\nAccuracy")
print(accuracy)

# -----------------------------------
# GridSearchCV
# -----------------------------------

from sklearn.model_selection import GridSearchCV

params = {
    "C":[0.1,1,10],
    "solver":["liblinear"]
}

grid = GridSearchCV(
    LogisticRegression(),
    params,
    cv=3
)

grid.fit(X_train, y_train)

# -----------------------------------
# Best Parameters
# -----------------------------------

print("\nBest Parameters")
print(grid.best_params_)

# -----------------------------------
# Best Score
# -----------------------------------

print("\nBest Cross Validation Score")
print(grid.best_score_)
from sklearn.metrics import confusion_matrix
cm = confusion_matrix(y_test, prediction)

print(cm)
from sklearn.metrics import classification_report
print(classification_report(y_test, prediction))
from sklearn.tree import DecisionTreeClassifier
dt_model = DecisionTreeClassifier()
dt_model.fit(X_train, y_train)
dt_pred = dt_model.predict(X_test)
dt_accuracy = accuracy_score(y_test, dt_pred)

print(dt_accuracy)
from sklearn.ensemble import RandomForestClassifier
rf_model = RandomForestClassifier()
rf_model.fit(X_train, y_train)
rf_pred = rf_model.predict(X_test)
rf_accuracy = accuracy_score(y_test, rf_pred)

print(rf_accuracy)
print("Logistic Regression:", accuracy)

print("Decision Tree:", dt_accuracy)

print("Random Forest:", rf_accuracy)

