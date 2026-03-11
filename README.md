# 🚀 GMV Prediction Model

A machine learning model to predict **Gross Merchandise Value (GMV)** for support campaigns using advanced regression analysis.

## 📊 Features

- **Multiple Regression Models**: Linear, Ridge, Lasso, Random Forest, Gradient Boosting
- **Automatic Model Selection**: Chooses the best performing model based on R² score
- **Data Preprocessing**: Handles categorical variables, missing values, and feature scaling
- **Comprehensive Evaluation**: MAE, RMSE, R² metrics with visualizations
- **Easy Deployment**: Save/load trained models for production use

## 🛠️ Installation

```bash
git clone https://github.com/yourusername/gmv-prediction-model.git
cd gmv-prediction-model
pip install -r requirements.txt
```

## 📈 Quick Start

### 1. With Your Own Data

```python
from gmv_predictor import GMVPredictor

# Initialize predictor
predictor = GMVPredictor()

# Load your CSV data (must contain a 'gmv' column)
predictor.load_data('your_campaign_data.csv')

# Explore data
predictor.explore_data()

# Preprocess and train
X, y = predictor.preprocess_data(target_column='gmv')
predictor.train_models(X, y)

# Visualize results
predictor.visualize_results()

# Save model
predictor.save_model('my_gmv_model.joblib')
```

### 2. With Sample Data

```python
# Run the complete pipeline with generated sample data
python gmv_predictor.py
```

### 3. Making Predictions

```python
import pandas as pd
from gmv_predictor import GMVPredictor

# Load trained model
predictor = GMVPredictor.load_model('gmv_prediction_model.joblib')

# Prepare new campaign data
new_campaigns = pd.DataFrame({
    'campaign_type': ['Email', 'Social'],
    'budget': [10000, 15000],
    'duration_days': [30, 45],
    'audience_size': [50000, 75000],
    'ctr_percent': [3.2, 2.8],
    'cpc': [1.5, 2.1],
    'conversion_rate': [0.05, 0.04],
    'avg_order_value': [85, 120]
})

# Get predictions
predictions = predictor.predict(new_campaigns)
print(f"Predicted GMV: ${predictions[0]:,.2f} and ${predictions[1]:,.2f}")
```

## 📋 Data Requirements

Your CSV file should contain:

### Required
- **GMV column**: Target variable (any column with 'gmv' in the name)

### Recommended Features
- `campaign_type`: Email, Social, Display, Search, etc.
- `budget`: Campaign budget in dollars
- `duration_days`: Campaign duration
- `audience_size`: Target audience size
- `ctr_percent`: Click-through rate percentage
- `cpc`: Cost per click
- `conversion_rate`: Conversion rate (0-1)
- `avg_order_value`: Average order value

## 🎯 Model Performance

The system trains and compares multiple models:

| Model | Description | Use Case |
|-------|-------------|----------|
| **Linear Regression** | Simple linear relationship | Baseline model |
| **Ridge Regression** | L2 regularization | Prevents overfitting |
| **Lasso Regression** | L1 regularization + feature selection | Sparse features |
| **Random Forest** | Ensemble of decision trees | Non-linear patterns |
| **Gradient Boosting** | Sequential ensemble learning | Complex patterns |

## 📊 Output Files

After training, you'll get:

- `gmv_prediction_model.joblib` - Trained model package
- `correlation_matrix.png` - Feature correlation heatmap
- `model_performance.png` - Model evaluation charts
  - Actual vs Predicted scatter plot
  - Residuals analysis
  - Feature importance (when available)
  - Residuals distribution

## 🔧 API Reference

### GMVPredictor Class

#### Methods

- `load_data(csv_path)` - Load CSV data
- `explore_data()` - Exploratory data analysis
- `preprocess_data(target_column='gmv')` - Data preprocessing
- `train_models(X, y)` - Train and compare models
- `visualize_results()` - Generate performance charts
- `predict(new_data)` - Make predictions
- `save_model(filepath)` - Save trained model
- `load_model(filepath)` - Load saved model (class method)

#### Usage Example

```python
from gmv_predictor import GMVPredictor, generate_sample_data

# Generate sample data for testing
generate_sample_data(n_samples=1000)

# Full pipeline
predictor = GMVPredictor()
predictor.load_data('sample_campaign_data.csv')
predictor.explore_data()

X, y = predictor.preprocess_data()
results = predictor.train_models(X, y)
predictor.visualize_results()
predictor.save_model()
```

## 📈 Sample Data Generator

```python
from gmv_predictor import generate_sample_data

# Generate 1000 sample campaigns
df = generate_sample_data(n_samples=1000)
```

## 🚀 Production Deployment

### Flask API Example

```python
from flask import Flask, request, jsonify
from gmv_predictor import GMVPredictor
import pandas as pd

app = Flask(__name__)
predictor = GMVPredictor.load_model('gmv_prediction_model.joblib')

@app.route('/predict', methods=['POST'])
def predict_gmv():
    data = pd.DataFrame([request.json])
    prediction = predictor.predict(data)
    return jsonify({'predicted_gmv': float(prediction[0])})

if __name__ == '__main__':
    app.run(debug=True)
```

### Docker Deployment

```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
EXPOSE 5000

CMD ["python", "app.py"]
```

## 🧪 Testing

Run the model with sample data:

```bash
python gmv_predictor.py
```

Expected output:
- Model training results with performance metrics
- Best model selection
- Generated visualizations
- Saved model file

## 📊 Performance Metrics

- **MAE (Mean Absolute Error)**: Average prediction error in dollars
- **RMSE (Root Mean Square Error)**: Standard deviation of prediction errors
- **R² Score**: Proportion of variance explained (0-1, higher is better)

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Add your improvements
4. Submit a pull request

## 📄 License

MIT License - feel free to use for commercial purposes.

## 📧 Contact

For questions or support, please open an issue on GitHub.

---

**Made with ❤️ for data-driven marketing optimization**