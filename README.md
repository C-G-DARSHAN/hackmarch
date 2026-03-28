# Longevity Hack

An AI-powered Streamlit application for longevity prediction and personalized health insights using machine learning.

## Features

- **Biological Age Prediction**: Uses Random Forest models to estimate biological age based on health metrics
- **Health Risk Assessment**: Calculates 10-year cardiovascular risk percentage
- **Interactive Simulations**: Adjust sleep, steps, and water intake to see real-time impact on longevity metrics
- **Explainable AI Coach**: Provides personalized recommendations for optimal health ranges
- **Longevity CoPilot**: Chat interface for health-related questions and guidance
- **Privacy-Focused**: All processing happens locally in RAM with no data persistence

## Requirements

- Python 3.8+
- Dependencies listed in `requirements.txt`

## Installation

1. Clone the repository:
   ```bash
   git clone <your-repo-url>
   cd longevity-hack
   ```

2. Create a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. Ensure `health_dataset.csv` is in the same directory as `app.py`
2. Run the application:
   ```bash
   streamlit run app.py
   ```
3. Open your browser to the provided URL (usually http://localhost:8501)

## Data

The application uses `health_dataset.csv` containing health metrics such as:
- Age, BMI, resting heart rate, blood pressure
- Blood sugar, cholesterol levels
- Sleep hours, daily steps, exercise minutes
- Water intake, alcohol consumption
- Smoking status, diet quality, stress level
- Family history of heart disease

## Model Details

- **Algorithm**: Random Forest Regressor
- **Features**: 15 health metrics including encoded categorical variables
- **Targets**: Biological age and cardiovascular risk
- **Training**: Performed on loaded dataset with feature engineering

## Disclaimer

This is a simplified demonstration model for educational purposes. Real longevity assessment requires comprehensive clinical evaluation by healthcare professionals. The predictions are not medical advice.

## Sources

- World Health Organization (WHO) guidelines
- Mayo Clinic sleep recommendations
- Clinical studies on biological age markers# hackmarch
