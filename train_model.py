import pickle
import os
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

save_path = os.path.expanduser("~/mnist_random_forest.pkl")

X , y = fetch_openml("mnist_784", version=1, return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

clf = RandomForestClassifier(n_jobs=-1, random_state=42)
clf.fit(X_train, y_train)
print(clf.score(X_test, y_test))
with open(save_path, "wb") as f:
    pickle.dump(clf, f)

    