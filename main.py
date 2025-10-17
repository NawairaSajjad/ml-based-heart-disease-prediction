import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import root_mean_squared_error,accuracy_score

df = pd.read_csv("heart.csv")
print(f"Shape of df :{df.shape}\nColumns of df : {df.columns}")

split = StratifiedShuffleSplit( n_splits= 1, test_size = 0.2, random_state= 40)
for train_index,test_index in split.split(df,df["target"]) :
    train_set = df.loc[train_index]
    test_set = df.loc[test_index]

x_train = train_set.copy()
y_train = train_set["target"].copy()

train = x_train.drop("target",axis =1)

x_pipeline  = Pipeline([
   ( "impute",SimpleImputer(strategy= "mean"),),
   (    "Scaler",StandardScaler()),
])

fitting_ds = x_pipeline.fit_transform(train)
print(fitting_ds.shape)

log_reg = LogisticRegression()
log_reg.fit(fitting_ds,y_train)

prediction = log_reg.predict(fitting_ds)


log_rmse=root_mean_squared_error(y_train, prediction)
accuracy = accuracy_score(y_train, prediction)
print(f"error : {round(log_rmse, 3)}")
print(f"Accurate : {round(accuracy, 3)}")

