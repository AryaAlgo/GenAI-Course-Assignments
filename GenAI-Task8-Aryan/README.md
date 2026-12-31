# Assignment 8: Streamlit (Basic App Building)

## Overview
This submission contains four beginner-friendly Streamlit web apps built for Assignment 8, focusing on core UI widgets (`st.text_input`, `st.number_input`, `st.slider`, `st.selectbox`, `st.button`, sidebar inputs) and outputs (`st.write`, `st.success`, `st.error`, `st.table`, `st.metric`, `st.bar_chart`) without sessions, APIs, databases, or pandas DataFrames.

## Folder Structure
```text
GenAI-Task8-Aryan/
├── README.md
└── streamlit_assignment/
    ├── app_basic.py
    ├── app_discount.py
    ├── app_product_form.py
    └── app_dashboard.py
```

## App Breakdown
- **`app_basic.py` (Task 1):** Displays `"Welcome to Streamlit!"`, takes the user's name, and greets them on clicking `"Greet Me"`.
- **`app_discount.py` (Task 2):** Takes a product price and a 0–50% discount slider, calculates the discounted price on button click with `st.success()`, and displays a Before/After comparison table using a list of lists.
- **`app_product_form.py` (Task 3):** Uses sidebar inputs for product name, category, and price with an `"Add Product"` button that displays a success message and clean product summary.
- **`app_dashboard.py` (Task 4):** Displays `"Simple Sales Dashboard"`, lets the user choose a month (`January`–`April`) to inspect its sales via `st.metric()`, and plots monthly sales with `st.bar_chart(list(sales.values()))`.

## How to Run
Install Streamlit if not already installed:
```bash
pip3 install streamlit
```

Run any app from inside `streamlit_assignment/`:
```bash
cd streamlit_assignment
streamlit run app_basic.py
streamlit run app_discount.py
streamlit run app_product_form.py
streamlit run app_dashboard.py
```
