# Food Delivery Time Prediction

Predict delivery duration in minutes from order details such as delivery-person information, distance, weather, traffic, time of day, and vehicle attributes.

This project uses supervised regression to compare multiple machine-learning models and identify the best-performing predictor.

## Results

| Model | Test R² | Test RMSE (minutes) | Train R² | Notes |
|---|---:|---:|---:|---|
| Linear Regression | 0.57 | 6.21 | 0.58 | Baseline model |
| Decision Tree | 0.67 | 5.46 | 1.00 | Overfits the training data |
| Random Forest | 0.82 | 4.03 | 0.97 | Strong performance |
| XGBoost (tuned) | 0.83 | 3.91 | 0.85 | Best model and healthiest train/test gap |

The tuned XGBoost model is off by approximately 4 minutes on average.

## Project Approach

1. Load and inspect the raw dataset.
2. Clean malformed text and missing values.
3. Perform exploratory data analysis.
4. Calculate delivery distance using the Haversine formula.
5. Extract the order hour from timestamps.
6. Encode categorical features and scale numeric features.
7. Train and compare:
   - Linear Regression
   - Decision Tree
   - Random Forest
   - XGBoost
8. Tune XGBoost using randomized hyperparameter search.
9. Evaluate with RMSE, R², and adjusted R².
10. Save the best model for inference.

## Dataset

The dataset, [Food Delivery Collected Dataset.csv](Food%20Delivery%20Collected%20Dataset.csv), contains historical food-delivery orders.

Key features include:

- Delivery-person age
- Delivery-person rating
- Restaurant latitude and longitude
- Delivery-location latitude and longitude
- Order date and time
- Weather conditions
- Road traffic density
- Vehicle condition
- Vehicle and order type
- Number of multiple deliveries
- Festival status
- City type

The target column is `Time_taken(min)`.

Example cleaning performed in the notebook:

- `conditions Sunny` → `Sunny`
- `(min) 24` → `24`
- Missing or malformed values are handled before training.

## Technologies

- Python
- pandas
- NumPy
- Matplotlib
- seaborn
- scikit-learn
- XGBoost
- joblib
- Jupyter Notebook

## Running the Project

### 1. Clone the repository

```bash
git clone https://github.com/<humanayush>/food-delivery-time-prediction.git
cd food-delivery-time-prediction
