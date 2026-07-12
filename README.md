# Sales Analytics Streamlit App

This project contains a four-page Streamlit app for sales dashboards, short-term forecasting, anomaly reporting, and product demand segmentation.

## Run Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

Use the sidebar uploader to upload your own CSV dataset. The app also automatically uses `sales_data.csv`, `Superstore.csv`, `Sample - Superstore.csv`, or the same filenames inside a `data/` folder when present. If none are found, it generates a realistic sample dataset so the app still works.

Expected columns are:

- `Order Date` or `Date`
- `Sales`
- `Region`
- `Category`
- `Sub-Category`

## Streamlit Community Cloud Deployment

1. Push this folder to a GitHub repository.
2. Go to `https://share.streamlit.io/`.
3. Select **New app**.
4. Choose the repository, branch, and `app.py` as the main file.
5. Click **Deploy**.

Streamlit Community Cloud will install the packages from `requirements.txt` automatically.
