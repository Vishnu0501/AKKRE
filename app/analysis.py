import pickle
from sklearn.linear_model import LogisticRegression


def load_sklearn_model():
    with open("models/sklearn/model.pkl", "rb") as f:
        return pickle.load(f)




def sklearn_predict(text: str):
    model = load_sklearn_model()
    return model.predict([[len(text)]])[0]