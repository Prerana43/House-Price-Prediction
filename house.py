import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import VotingRegressor, VotingClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import r2_score, mean_absolute_error, accuracy_score

df = pd.read_csv("house_data.csv")

print(df.head())

# LOAD DATA

df = pd.read_csv("house_data.csv")

df = df[['GrLivArea', 'BedroomAbvGr', 'FullBath',
         'OverallQual', 'YearBuilt', 'SalePrice']]

df = df.dropna()

X = df[['GrLivArea', 'BedroomAbvGr', 'FullBath',
        'OverallQual', 'YearBuilt']]
y = df['SalePrice']

# TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# PRICE MODELS (ENSEMBLE)

lr = LinearRegression()
dt = DecisionTreeRegressor(random_state=42)
rf = RandomForestRegressor(n_estimators=100, random_state=42)

ensemble = VotingRegressor([
    ('lr', lr),
    ('dt', dt),
    ('rf', rf)
])

# Train models
lr.fit(X_train, y_train)
dt.fit(X_train, y_train)
rf.fit(X_train, y_train)
ensemble.fit(X_train, y_train)

# Predictions
pred_lr = lr.predict(X_test)
pred_dt = dt.predict(X_test)
pred_rf = rf.predict(X_test)
pred_en = ensemble.predict(X_test)

# Evaluation
print("----- PRICE MODEL -----")
print("Linear R2:", r2_score(y_test, pred_lr))
print("Decision Tree R2:", r2_score(y_test, pred_dt))
print("Random Forest R2:", r2_score(y_test, pred_rf))
print("Ensemble R2:", r2_score(y_test, pred_en))

# Save ensemble model (best choice for app)
pickle.dump(ensemble, open('price_model.pkl', 'wb'))

#  CATEGORY MODEL (ENSEMBLE CLASSIFIER)

df['price_category'] = np.where(df['SalePrice'] < 150000, 0,
                        np.where(df['SalePrice'] < 300000, 1, 2))

y2 = df['price_category']

X_train2, X_test2, y_train2, y_test2 = train_test_split(
    X, y2, test_size=0.2, random_state=42
)

clf_lr = LogisticRegression(max_iter=1000)
clf_dt = DecisionTreeClassifier(random_state=42)
clf_rf = RandomForestClassifier(n_estimators=100, random_state=42)

ensemble_clf = VotingClassifier([
    ('lr', clf_lr),
    ('dt', clf_dt),
    ('rf', clf_rf)
], voting='hard')

# Train classifiers
clf_lr.fit(X_train2, y_train2)
clf_dt.fit(X_train2, y_train2)
clf_rf.fit(X_train2, y_train2)
ensemble_clf.fit(X_train2, y_train2)

# Predictions
pred_c_lr = clf_lr.predict(X_test2)
pred_c_dt = clf_dt.predict(X_test2)
pred_c_rf = clf_rf.predict(X_test2)
pred_c_en = ensemble_clf.predict(X_test2)

# Evaluation
print("\n----- CATEGORY MODEL -----")
print("Linear Accuracy:", accuracy_score(y_test2, pred_c_lr))
print("Decision Tree Accuracy:", accuracy_score(y_test2, pred_c_dt))
print("Random Forest Accuracy:", accuracy_score(y_test2, pred_c_rf))
print("Ensemble Accuracy:", accuracy_score(y_test2, pred_c_en))

# Save classifier
pickle.dump(ensemble_clf, open('category_model.pkl', 'wb'))

#  GRAPHS (ALL MODELS)


plt.figure(figsize=(10, 8))

plt.subplot(2, 2, 1)
plt.scatter(y_test, pred_lr)
plt.title("Linear Regression")

plt.subplot(2, 2, 2)
plt.scatter(y_test, pred_dt)
plt.title("Decision Tree")

plt.subplot(2, 2, 3)
plt.scatter(y_test, pred_rf)
plt.title("Random Forest")

plt.subplot(2, 2, 4)
plt.scatter(y_test, pred_en)
plt.title("Ensemble")

plt.tight_layout()
plt.show()