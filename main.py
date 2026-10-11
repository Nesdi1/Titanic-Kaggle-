import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
titanic_test_df = pd.read_csv('titanic_test.csv')
train_df = pd.read_csv('train.csv')
average_age = train_df['Age'].mean()
train_df['Age'] = train_df['Age'].fillna(average_age)
train_df['Sex'] = train_df['Sex'].map({'male':0, 'female':1})
titanic_test_df['Sex'] = titanic_test_df['Sex'].map({'male':0, 'female':1})
titanic_test_df['Age'] = titanic_test_df['Age'].fillna(average_age)
model = RandomForestClassifier()
model.fit(train_df[['Age', 'Sex', 'Pclass']], train_df['Survived'])
model.predict(titanic_test_df[['Age', 'Sex', 'Pclass']])
predictions = model.predict(titanic_test_df[['Age', 'Sex', 'Pclass']])
print(predictions)