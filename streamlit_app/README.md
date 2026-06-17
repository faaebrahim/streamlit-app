# Response Predictor — Streamlit App

A live prediction tool: enter process Factor values, get predicted Response
values from the baseline Ridge regression models trained in Task 3.

## Folder structure

```
streamlit_app/
├── app.py                          # the Streamlit app
├── requirements.txt                # dependencies for deployment
└── outputs/
    ├── scaler_pipeline_v1.0.pkl    # StandardScaler fitted in Task 2
    ├── baseline_models_v1.0.pkl    # dict of 10 trained Ridge models (one per Response)
    ├── factor_ranges_v1.0.pkl      # min/max/mean per factor (for sliders)
    ├── column_names_v1.0.pkl       # factor_cols / response_cols lists
    └── real_samples_v1.0.csv       # the 7 real lab samples (for the "load example" feature)
```

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

This opens the app at `http://localhost:8501`.

## Deploy to Streamlit Community Cloud (free, public link)

1. **Push this folder to a GitHub repository.**
   The whole `streamlit_app/` folder — `app.py`, `requirements.txt`, and the
   `outputs/` folder with all five files — must be committed. The `.pkl`
   files are small (a few KB each) so this is fine for a normal repo.

   ```bash
   git init
   git add app.py requirements.txt outputs/
   git commit -m "response predictor"
   git remote add origin https://github.com/<your-username>/<repo-name>.git
   git push -u origin main
   ```

2. **Go to [share.streamlit.io](https://share.streamlit.io)** and sign in
   with GitHub.

3. **Click "New app"**, then select:
   - Repository: `<your-username>/<repo-name>`
   - Branch: `main`
   - Main file path: `app.py`

4. **Click "Deploy".** Streamlit Cloud installs `requirements.txt`
   automatically and starts the app. First deploy takes 1–2 minutes.

5. You'll get a public URL like:
   `https://<your-app-name>.streamlit.app`

   Share this link with anyone — no login required to use it.

## Updating the app later

Any time you retrain a model or change `app.py`, just `git push` again —
Streamlit Cloud automatically redeploys within ~30 seconds.

## Regenerating the `outputs/` files

If you retrain models in the notebook (e.g. switch the augmentation method,
add Task 4 models, or change the target response), regenerate the five
files in `outputs/` and re-push. The app always loads whatever is in that
folder — it does not retrain anything itself.

## Notes on the app's design choices

- **Caching (`@st.cache_resource` / `@st.cache_data`):** model and data
  loading only happens once per session, not on every slider move or
  button click. This is required in Streamlit — without it, the app would
  reload the `.pkl` files from disk on every single interaction.
- **Confidence labels:** each predicted Response shows its test-set R² from
  Task 3. `Response_9` has a notably weak R² (0.125) — the app surfaces
  this honestly rather than hiding it, so a engineer doesn't
  over-trust a prediction the model genuinely isn't good at.
- **Range warnings:** sliders allow exploring slightly beyond the real data
  range, but flag when the user does so — predictions outside the training
  range are extrapolations and less trustworthy, given there are only 7
  real lab samples behind this model.
