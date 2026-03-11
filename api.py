#!/usr/bin/env python3
"""
GMV Prediction API
==================

Flask API for serving GMV predictions in production.

Usage:
    python api.py

Endpoints:
    POST /predict - Make GMV predictions
    GET /health - Health check
    GET / - API documentation
"""

from flask import Flask, request, jsonify, render_template_string
import pandas as pd
import numpy as np
from gmv_predictor import GMVPredictor
import os
import logging

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)

# Load model at startup
MODEL_PATH = 'gmv_prediction_model.joblib'
predictor = None

try:
    if os.path.exists(MODEL_PATH):
        predictor = GMVPredictor.load_model(MODEL_PATH)
        logging.info("✅ Model loaded successfully")
    else:
        logging.warning("⚠️ Model file not found - training new model...")
        # Train a new model with sample data
        from gmv_predictor import generate_sample_data
        generate_sample_data()
        
        temp_predictor = GMVPredictor()
        temp_predictor.load_data('sample_campaign_data.csv')
        X, y = temp_predictor.preprocess_data()
        temp_predictor.train_models(X, y)
        temp_predictor.save_model(MODEL_PATH)
        predictor = temp_predictor
        logging.info("✅ New model trained and ready")
except Exception as e:
    logging.error(f"❌ Error loading model: {e}")

@app.route('/')
def documentation():
    """API documentation"""
    docs = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>GMV Prediction API</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 40px; }
            code { background-color: #f4f4f4; padding: 10px; display: block; margin: 10px 0; }
            .endpoint { background-color: #e8f4f8; padding: 15px; margin: 15px 0; border-left: 4px solid #2196F3; }
        </style>
    </head>
    <body>
        <h1>🚀 GMV Prediction API</h1>
        <p>Machine learning API for predicting Gross Merchandise Value of support campaigns.</p>
        
        <div class="endpoint">
            <h3>POST /predict</h3>
            <p>Make GMV predictions for campaign data.</p>
            <h4>Request Body:</h4>
            <code>
{
    "campaign_type": "Email",
    "budget": 15000,
    "duration_days": 30,
    "audience_size": 50000,
    "ctr_percent": 3.5,
    "cpc": 1.2,
    "conversion_rate": 0.05,
    "avg_order_value": 85
}
            </code>
            <h4>Response:</h4>
            <code>
{
    "predicted_gmv": 12450.75,
    "status": "success",
    "model_used": "Random Forest"
}
            </code>
        </div>
        
        <div class="endpoint">
            <h3>POST /predict/batch</h3>
            <p>Make predictions for multiple campaigns.</p>
            <h4>Request Body:</h4>
            <code>
{
    "campaigns": [
        {"campaign_type": "Email", "budget": 15000, ...},
        {"campaign_type": "Social", "budget": 20000, ...}
    ]
}
            </code>
        </div>
        
        <div class="endpoint">
            <h3>GET /health</h3>
            <p>Health check endpoint.</p>
        </div>
        
        <h3>🔧 curl Examples</h3>
        <code>
# Single prediction
curl -X POST http://localhost:5000/predict \\
  -H "Content-Type: application/json" \\
  -d '{
    "campaign_type": "Email",
    "budget": 15000,
    "duration_days": 30,
    "audience_size": 50000,
    "ctr_percent": 3.5,
    "cpc": 1.2,
    "conversion_rate": 0.05,
    "avg_order_value": 85
  }'

# Health check
curl http://localhost:5000/health
        </code>
    </body>
    </html>
    """
    return docs

@app.route('/health')
def health_check():
    """Health check endpoint"""
    status = {
        'status': 'healthy' if predictor is not None else 'unhealthy',
        'model_loaded': predictor is not None,
        'api_version': '1.0.0'
    }
    
    if predictor:
        status['model_features'] = predictor.feature_names
        status['model_type'] = type(predictor.model).__name__
    
    return jsonify(status)

@app.route('/predict', methods=['POST'])
def predict_single():
    """Make a single GMV prediction"""
    try:
        if predictor is None:
            return jsonify({'error': 'Model not loaded'}), 500
        
        data = request.json
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Convert single prediction to DataFrame
        df = pd.DataFrame([data])
        
        # Validate required features
        missing_features = set(predictor.feature_names) - set(df.columns)
        if missing_features:
            return jsonify({
                'error': f'Missing required features: {list(missing_features)}',
                'required_features': predictor.feature_names
            }), 400
        
        # Make prediction
        prediction = predictor.predict(df[predictor.feature_names])
        
        return jsonify({
            'predicted_gmv': float(prediction[0]),
            'status': 'success',
            'model_used': type(predictor.model).__name__
        })
    
    except Exception as e:
        logging.error(f"Prediction error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/predict/batch', methods=['POST'])
def predict_batch():
    """Make predictions for multiple campaigns"""
    try:
        if predictor is None:
            return jsonify({'error': 'Model not loaded'}), 500
        
        data = request.json
        if not data or 'campaigns' not in data:
            return jsonify({'error': 'No campaigns data provided'}), 400
        
        # Convert to DataFrame
        df = pd.DataFrame(data['campaigns'])
        
        # Validate features
        missing_features = set(predictor.feature_names) - set(df.columns)
        if missing_features:
            return jsonify({
                'error': f'Missing required features: {list(missing_features)}',
                'required_features': predictor.feature_names
            }), 400
        
        # Make predictions
        predictions = predictor.predict(df[predictor.feature_names])
        
        return jsonify({
            'predictions': [float(p) for p in predictions],
            'total_predicted_gmv': float(sum(predictions)),
            'status': 'success',
            'model_used': type(predictor.model).__name__,
            'campaigns_processed': len(predictions)
        })
    
    except Exception as e:
        logging.error(f"Batch prediction error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/model/info')
def model_info():
    """Get model information"""
    if predictor is None:
        return jsonify({'error': 'Model not loaded'}), 500
    
    return jsonify({
        'model_type': type(predictor.model).__name__,
        'features': predictor.feature_names,
        'feature_count': len(predictor.feature_names),
        'preprocessing': {
            'scaler': type(predictor.scaler).__name__,
            'label_encoders': list(predictor.label_encoders.keys())
        }
    })

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Endpoint not found'}), 404

@app.errorhandler(500)
def internal_error(error):
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    print("🚀 Starting GMV Prediction API...")
    print("📖 Documentation: http://localhost:5000/")
    print("🔍 Health check: http://localhost:5000/health")
    print("🎯 Predictions: http://localhost:5000/predict")
    
    app.run(debug=True, host='0.0.0.0', port=5000)