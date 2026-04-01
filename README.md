# Calories Burnt Prediction - Streamlit App

A comprehensive web application for predicting calories burnt during exercise using machine learning models.

## Features

- 📊 **Data Analysis**: Explore and visualize the dataset
- 📈 **Model Comparison**: Compare 2 different ML models
- 🎯 **Predictions**: Make predictions based on user inputs
- 🔥 **Interactive UI**: Beautiful and intuitive interface using Streamlit

## Installation

1. Navigate to the project directory:
```bash
cd calories_streamlit_app
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Make sure `calories.csv` is in the parent directory of this folder

## Running the App

Run the Streamlit app:
```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`

## Project Structure

```
calories_streamlit_app/
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
└── README.md          # This file
```

## Features Breakdown

### 🏠 Home Tab
- Overview of the application
- Dataset statistics

### 📊 Data Analysis Tab
- Dataset information
- Statistical summary
- Scatter plots (Height vs Weight)
- Feature relationships with Calories
- Correlation heatmap

### 📈 Model Performance Tab
- Performance metrics for all models
- Mean Absolute Error (MAE) comparison
- R² Score comparison
- Best model identification

### 🎯 Make Prediction Tab
- Interactive input sliders for:
  - Gender
  - Age
  - Height
  - Heart Rate
  - Body Temperature
- Select any trained model for prediction
- View predictions from all models
- Statistical summary of predictions

## Models Used

1. **Linear Regression** - Simple, fast, and interpretable baseline model for linear relationships
2. **Random Forest** - Ensemble method, robust to outliers and excellent for capturing complex patterns

## Input Features

- **Gender**: Male/Female
- **Age**: 18-80 years
- **Height**: 140-210 cm
- **Heart Rate**: 50-200 bpm
- **Body Temperature**: 35-42°C

## Requirements

- Python 3.7+
- Streamlit
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost

## License

This project is open source and available for educational purposes.
