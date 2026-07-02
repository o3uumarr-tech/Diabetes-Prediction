import streamlit as st
df = pd.read_csv(r"C:\Users\hp\Desktop\diabetes - diabetes.csv")

df.info()

df.describe()

sns.countplot(x='Outcome', data=df)
plt.show()

sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.show()

df.isnull().sum()

cols = ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI']
(df[cols] == 0).sum()

df[cols] = df[cols].replace(0, df[cols].median())

# because it's better against outliers

x = df.drop(columns=['Outcome'])
y = df['Outcome']

x_trian, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=0
)

svc = SVC(kernel='linear', C=0.001)

svc

svc.fit(x_trian, y_train)

y_pred = svc.predict(x_test)

print("accuracy score is:", accuracy_score(y_test, y_pred))
print("classification report is:", classification_report(y_test, y_pred))

svc = SVC(kernel='rbf', C=0.001)

svc.fit(x_trian, y_train)

y_pred = svc.predict(x_test)

print("accuracy score is:", accuracy_score(y_test, y_pred))
print("classification report is:", classification_report(y_test, y_pred))

svc = SVC(kernel='poly', C=0.001)

svc.fit(x_trian, y_train)

y_pred = svc.predict(x_test)

print("accuracy score is:", accuracy_score(y_test, y_pred))
print("classification report is:", classification_report(y_test, y_pred))

# linear is the one with the highest accuracy score

model = SVC()

params = {
    'kernel': ['linear', 'ploy', 'rbf'],
    'C': [0.01, 0.1, 1, 10],
    'gamma': [0.01, 0.1, 1, 10]
}

grid = GridSearchCV(model, params)

grid.fit(x_trian, y_train)

best_model = grid.best_estimator_

grid.best_params_

accuracy_score(y_test, y_pred)

classification_report(y_test, y_pred)

num_sv = len(best_model.support_)

ratio_sv = num_sv / len(x_trian)

num_sv

ratio_sv

# support vectors are important because they define the decision boundary
# and the model will change without them

x_noisy = x.copy()

x_noisy['Glucose'] = np.random.normal(0, 10, len(x_noisy))

x_train, x_test, y_train, y_test = train_test_split(
    x_noisy, y, test_size=0.2, random_state=42
)

model.fit(x_train, y_train)

y_pred = model.predict(x_test)



















