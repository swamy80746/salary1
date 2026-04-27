import pandas as pd
import numpy as np
import streamlit as st

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

df=pd.read_csv('ex1.csv')

le=LabelEncoder()

df['Department']=le.fit_transform(df['Department'])
df['Education']=le.fit_transform(df['Education'])

model=LinearRegression()

xtrain,xtest,ytrain,ytest=train_test_split(df[['Age','Experience','Department','Education']],df['Salary'],train_size=0.8)

model.fit(xtrain,ytrain)

age=st.number_input('Enter Age')
experience=st.number_input('Enter Experience ')
department=st.number_input('Enter department ')
education=st.number_input('Enter education')

pre=model.predict([[age,experience,department,education]])

if st.button('Enter the button'):
    st.text(f"the salary is {pre}")
st.camera_input('open camera')