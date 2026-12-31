import streamlit as st

st.title("Product Entry Form")

st.sidebar.header("Enter Product Details")
product_name = st.sidebar.text_input("Product Name")
category = st.sidebar.selectbox(
    "Category",
    ["Electronics", "Accessories", "Clothing", "Home Appliances", "Books"]
)
price = st.sidebar.number_input("Price", min_value=0.0, step=10.0)

if st.sidebar.button("Add Product"):
    if product_name.strip():
        st.success("Product added successfully!")
        st.write(f"**Product Name:** {product_name.strip()}")
        st.write(f"**Category:** {category}")
        st.write(f"**Price:** {price:.2f}")
    else:
        st.error("Please enter a product name.")
