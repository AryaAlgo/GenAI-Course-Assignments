import streamlit as st

st.title("Simple Sales Dashboard")
st.write("Select a month below to inspect monthly sales and view the sales overview.")

months = ["January", "February", "March", "April"]
sales = {
    "January": 1200,
    "February": 1500,
    "March": 900,
    "April": 2000
}

selected_month = st.selectbox("Select Month:", months)
st.metric(label=f"{selected_month} Sales", value=sales[selected_month])

st.subheader("Monthly Sales Overview")
st.bar_chart(list(sales.values()))
