import pandas as pd
from sklearn.datasets import load_iris

iris = load_iris(as_frame=True)
df = iris.frame
df.to_csv("datasets/iris.csv", index=False)
print("Created datasets/iris.csv")
print(df.head())
