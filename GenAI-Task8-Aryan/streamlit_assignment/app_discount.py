import streamlit as st

st.title("Discount Price Calculator")

original_price = st.number_input("Enter Product Price:", min_value=0.0, value=1000.0, step=10.0)
discount_percent = st.slider("Select Discount Percentage (%):", min_value=0, max_value=50, value=10)

if st.button("Calculate Discounted Price"):
    final_price = original_price - (original_price * discount_percent / 100)
    st.success(f"Final Price after {discount_percent}% discount: {final_price:.2f}")

    # Extra (optional): Comparison table using a simple list of lists
    comparison = [
        ["Before", f"{original_price:.2f}"],
        ["After", f"{final_price:.2f}"]
    ]
    st.table(comparison)
