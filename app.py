import streamlit as st 
import pandas as pd 
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

st.title("simple linear regression - salary prediction")


#step 1: upload and load
st.header("step 1:load and display data")
uploaded_file = st.file_uploader("upload csv file",type="csv")

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    st.dataframe(data)
    
    #step 2: visualize the data
    st.header("step 2:visualize Salary vs experience")
    fig,ax=plt.subplots()
    ax.scatter(data["YearsExperience"], data["Salary"],)
    ax.set_xlabel("Years of Experience")
    ax.set_ylabel("Salary")
    ax.set_title("Scatter Plot")
    st.pyplot(fig)
    
    #step 3: train model
    st.header("Step 3: Train Linear Regression Model")

X = data[["YearsExperience"]]  # FIXED: 2D DataFrame
Y = data["Salary"]             # 1D Series is fine

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

model = LinearRegression()
model.fit(X_train, Y_train)
st.success("Model trained successfully!")

# Step 4: Visualize Regression Line
st.header("Step 4: Visualize Regression Line")
fig2, ax2 = plt.subplots()
ax2.scatter(X, Y, color='blue', label='Actual data')
ax2.plot(X, model.predict(X), color='red', label='Regression Line')
ax2.set_xlabel("Years of Experience")
ax2.set_ylabel("Salary")
ax2.legend()
st.pyplot(fig2)


st.header("step 5:predict salary")
experience = st.number_input("enter years of experience:",min_value=0.0,step=0.1)
if st.button("Predict salary"):
    prediction = model.predict([[experience]])
    st.success(f"predicted Salary: {prediction[0]:,.2f}")