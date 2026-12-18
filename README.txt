# Breast Cancer Classification Streamlit App

## Files
- `app.py`: Streamlit GUI.
- `requirements.txt`: required Python packages.

## Run
1. Put your breast cancer `data.csv` file somewhere accessible.
2. Open a terminal in this folder.
3. Install packages:
   `pip install -r requirements.txt`
4. Start the app:
   `streamlit run app.py`
5. Upload `data.csv` in the sidebar.

## Expected CSV format
The dataset must contain a `diagnosis` column with `M` (malignant) and `B` (benign) labels, plus numeric feature columns.

The app preserves the notebook's label convention: malignant = 0 and benign = 1.
This is an educational project, not a medical diagnostic tool.
