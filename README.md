# RoadGuard AI

AI-powered Road Hazard Detection and Risk Mapping using Computer Vision.

## Features
- Road damage detection using YOLO
- Image-based hazard analysis
- Video-based road inspection
- Risk assessment and classification
- Geolocation and mapping
- Route planning and route surveys
- Analytics and report generation
- Streamlit web interface

## Technology Stack
- Python
- Streamlit
- YOLO / Ultralytics
- OpenCV
- PyTorch
- Pandas
- Folium

## Supported Model Classes
- Longitudinal Crack (D00)
- Transverse Crack (D10)
- Alligator Crack (D20)
- Pothole (D40)

## Installation

Clone the repository:

    git clone https://github.com/anushkakatariya05/RoadGuardAI.git
    cd RoadGuardAI

Create and activate a virtual environment:

    python -m venv .venv

Install dependencies:

    pip install -r requirements.txt

## Run the Application

    streamlit run app.py

## Run Tests

    python -m pytest -q

## Project Structure

    RoadGuardAI/
    ├── app.py
    ├── config.py
    ├── models/
    ├── modules/
    ├── tests/
    ├── components/
    ├── requirements.txt
    └── train_model.py

## Disclaimer
Detection results are model predictions and should be verified before making road-safety decisions.
