# GCD of Peak Intervals (Streamlit app)

Iterative vs recursive Euclidean algorithm applied to the gaps between weather peaks.

## Files (keep them in the repository root)
- `app.py` – the app (both GCD functions, peak detection, benchmark, charts)
- `sample_data.py` – reference results measured with the C++ desktop program
- `requirements.txt` – Python packages
- `weatherHistory.csv` – optional dataset; if present the app loads it automatically

## Run locally
    pip install -r requirements.txt
    streamlit run app.py

## Deploy on Streamlit Community Cloud
1. Push these files to a public GitHub repository.
2. Go to https://share.streamlit.io and sign in with GitHub.
3. Click **Create app** > deploy from an existing repository.
4. Choose the repository, branch `main`, main file path `app.py`, then **Deploy**.
5. After a few minutes the app is live at `https://<your-app-name>.streamlit.app`.

Free apps go to sleep after a period of inactivity; opening the link and clicking the wake-up button restarts it.
