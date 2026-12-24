# SmogSense Lahore dashboard

Run locally:
    pip install -r requirements.txt
    streamlit run app.py

Deploy (Streamlit Community Cloud): push this folder to a GitHub repository, then at share.streamlit.io choose the repo and `app.py`.
The app only reads the saved files in `data/` and `models/`: no live API calls and no database.

Rebuild the data files (optional): python prepare_data.py <SmogSenseData folder> <Step3 smogsense_step3_outputs folder>
