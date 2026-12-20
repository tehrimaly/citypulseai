# CityPulse AI

AI powered road damage reporting and repair prioritization for Pakistani cities.
Built for DATUM Society GenAI Mastermind, COMSATS University Islamabad, Sahiwal Campus.

## Problem
Damaged roads and potholes are hard to find, rank and repair. Citizens have no easy way to report them and officials have no clear priority list.

## What it does
1. A citizen uploads a road photo with a location.
2. A YOLOv8 model detects potholes and draws boxes.
3. Severity is computed from a transparent formula (below).
4. Duplicate reports within 30 meters are merged and counted.
5. Gemini writes a short repair advisory in English and Urdu using only the detection facts.
6. Officials (PIN protected) see a map, a priority list, and can mark reports Fixed.

## Severity formula
Total box area divided by image area. Over 0.15 is High, over 0.05 is Medium, otherwise Low.
If average model confidence is below 0.4 the result is shown as "Needs manual inspection".

## AI and dataset disclosure
1. Detection model: YOLOv8n (Ultralytics), fine tuned in Google Colab.
2. Dataset: DATASET_NAME_AND_LINK_HERE (Roboflow Universe, license CC BY 4.0).
3. Advisory text: Google Gemini API (free tier). It receives only severity, count, duplicate count and coordinates. Output is labeled "AI advisory".
4. AI coding assistance: this project was built with help from Claude (Anthropic). The full prompt log is linked in the submission.
5. Libraries: Streamlit, Folium, Pillow, SQLite.

## Responsible AI and security
1. AI output is advisory, not authoritative.
2. Uploads limited to jpg or png under 5 MB and validated as real images.
3. Official dashboard requires a PIN. API keys live only in server side secrets.
4. The LLM never receives user typed text, which prevents prompt injection.
5. Sample reports are SIMULATED and labeled in the dashboard.

## Limitations
The model may miss potholes in poor light or heavy shadow. Severity is a simple estimate from box size, not an engineering measurement. Locations are entered manually.

## Pakistan context
Mobile friendly single page app, works on low cost phones, Urdu advisory, free tier hosting, simulated data fallback if the Gemini API is offline.

## Run locally
```
pip install -r requirements.txt
copy .streamlit/secrets.toml.example to .streamlit/secrets.toml and fill it in
put best.pt next to app.py
streamlit run app.py
```

## Evaluator walkthrough
1. Open the live URL. Choose Citizen, upload a pothole photo, press Submit report.
2. Switch to Official, enter the PIN given in the submission form, view the map and priority list, press Mark Fixed.