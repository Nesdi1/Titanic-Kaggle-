import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
titanic_test_df = pd.read_csv('titanic_test.csv')
train_df = pd.read_csv('train.csv')
average_age = train_df['Age'].mean()
train_df['Age'] = train_df['Age'].fillna(average_age)
train_df['Sex'] = train_df['Sex'].map({'male':0, 'female':1})
titanic_test_df['Sex'] = titanic_test_df['Sex'].map({'male':0, 'female':1})
titanic_test_df['Age'] = titanic_test_df['Age'].fillna(average_age)
X = train_df[['Age', 'Sex', 'Pclass']]
y = train_df['Survived']
X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(random_state=1)
model.fit(X_train, y_train)
print('Точность:', accuracy_score(y_val, model.predict(X_val)))
model.fit(X, y)
predictions = model.predict(titanic_test_df[['Age', 'Sex', 'Pclass']])
print(predictions)