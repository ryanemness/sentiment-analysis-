import pandas as pd
df=pd.read_csv("/storage/emulated/0/Download/sentiment_dataset.csv")
print (df.head)
X=df["text"]
y=df["sentiment"]
from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test=train_test_split(X,y,
test_size=0.2,
random_state=42)
from sklearn.feature_extraction.text import TfidfVectorizer
tf=TfidfVectorizer()
X_train_numbers=tf.fit_transform(X_train)
X_test_numbers=tf.transform(X_test)
from sklearn.neighbors import KNeighborsClassifier
knn=KNeighborsClassifier()
knn.fit(X_train_numbers,y_train)
user_choice=(input("What's  your comment"))
user_choice=tf.transform([user_choice])
prediction=knn.predict(user_choice)
print (f" You comment is",prediction)