# Generated from: project_ML (1).ipynb
# Converted at: 2026-06-23T04:07:54.808Z
# Next step (optional): refactor into modules & generate tests with RunCell
# Quick start: pip install runcell

# ## Libraries


import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")
import joblib

# ## data collection


data=pd.read_csv(r"C:\Users\tejaj\OneDrive\Desktop\car price prediction\files\ford(1).csv")
data.head()

# ## EDA


print(data.shape)

print(data.info())

print(data.describe())

print(data.isnull().sum())

##EDA

sns.histplot(x="price",data=data,kde=True,bins=20)
plt.show()

sns.heatmap(data.corr(numeric_only=True),annot=True)
plt.show()

sns.boxplot(data=data,x="year",y="price")
plt.xticks(rotation=90)
plt.show()

sns.scatterplot(data=data,x="mileage",y="price")
plt.show()


sns.boxplot(data=data,x="engineSize",y="price")


print(data.columns)

sns.boxplot(data=data,x="transmission",y="price")
plt.xticks(rotation=90)
plt.show()

sns.boxplot(data=data,x="fuelType",y="price")
plt.xticks(rotation=90)
plt.show()

sns.boxplot(data=data,x="tax",y="price")
plt.xticks(rotation=90)
plt.show()

sns.boxplot(data=data,x="model",y="price")
plt.xticks(rotation=90)
plt.show()
# ## split the data


X=data.drop(columns="price")
y=data["price"]

print(X)


x_encode=pd.get_dummies(X,columns=["model","transmission","fuelType"],drop_first=True)

print(x_encode)

print(x_encode.columns)

x_encode=x_encode.astype("int")

print(x_encode.head())

#x_encode
#xlabel
#y

from sklearn.preprocessing import StandardScaler

numerics=["year","mileage","tax","mpg","engineSize"]
scaler=StandardScaler()
x_encode[numerics]=scaler.fit_transform(x_encode[numerics])

print(x_encode.head())

#x_encode
#xlabel
#y

# ## model selection and model training


from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score

x_train,x_test,y_train,y_test=train_test_split(x_encode,y,test_size=0.2)

model=LinearRegression()
model.fit(x_train,y_train)

# ## model evaluation


y_pred=model.predict(x_test)

print(y_pred)

print(y_test)

r2=r2_score(y_test,y_pred)
print("R2:",r2)

n=x_test.shape[0]
p=x_test.shape[1]
adjusted_r2=1-((1-r2)*(n-1)/(n-p-1))
print("Adjusted_r2:",adjusted_r2)

print("R2:",r2)

mse = mean_squared_error(y_test, y_pred)
print("MSE:", mse)

rmse = np.sqrt(mse)
print("RMSE:", rmse)

input_df=pd.DataFrame(0,index=[0],columns=x_encode.columns)

# ## model testing


print(input_df)

input_df["year"]=int(input("Enter the year:"))
input_df["mileage"]=int(input("Enter the mileage:"))
input_df["tax"]=int(input("Enter the tax:"))
input_df["mpg"]=float(input("Enter the mpg:"))
input_df["engineSize"]=float(input("Enter the engineSize:"))

model_input=input("Enter your model name:")
transmission=input("Enter your transmission type:")
fueltype=input("Enter your fueltype:")

for col in input_df.columns:
    if col.startswith("model_") and col==f'model_{model_input}':
        input_df[col]=1
    elif col.startswith("transmission_") and col==f'transmission_{transmission}':
        input_df[col]=1
    elif col.startswith("fuelType_") and col==f'fuelType_{fueltype}':
        input_df[col]=1
        

print(input_df)

numericss=["year","mileage","tax","mpg","engineSize"]
input_scaled = input_df.copy()

input_df[numericss]=scaler.transform(input_df[numericss])

prediction=model.predict(input_df)

print(scaler.feature_names_in_)

print(prediction)

joblib.dump(model, 'car_price_model.joblib')
joblib.dump(list(x_encode.columns), 'car_features.joblib')
joblib.dump(scaler, 'scaler.joblib')
