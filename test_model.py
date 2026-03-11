#!/usr/bin/env python3
"""
Test Script for GMV Prediction Model
====================================

Simple tests to validate model functionality.
"""

import pandas as pd
import numpy as np
from gmv_predictor import GMVPredictor, generate_sample_data
import os

def test_data_generation():
    """Test sample data generation"""
    print("🧪 Testing data generation...")
    df = generate_sample_data(n_samples=100)
    assert len(df) == 100
    assert 'gmv' in df.columns
    assert df['gmv'].min() >= 0
    print("✅ Data generation test passed")

def test_model_training():
    """Test model training pipeline"""
    print("🧪 Testing model training...")
    
    # Generate test data
    df = generate_sample_data(n_samples=200)
    df.to_csv('test_data.csv', index=False)
    
    # Initialize predictor
    predictor = GMVPredictor()
    predictor.load_data('test_data.csv')
    
    # Preprocess
    X, y = predictor.preprocess_data()
    assert X is not None
    assert y is not None
    assert len(X) == len(y)
    
    # Train
    results = predictor.train_models(X, y)
    assert len(results) > 0
    assert predictor.model is not None
    
    print("✅ Model training test passed")

def test_predictions():
    """Test making predictions"""
    print("🧪 Testing predictions...")
    
    # Generate and train model
    df = generate_sample_data(n_samples=200)
    df.to_csv('test_data.csv', index=False)
    
    predictor = GMVPredictor()
    predictor.load_data('test_data.csv')
    X, y = predictor.preprocess_data()
    predictor.train_models(X, y)
    
    # Test prediction
    test_data = pd.DataFrame({
        'campaign_type': ['Email'],
        'budget': [10000],
        'duration_days': [30],
        'audience_size': [50000],
        'ctr_percent': [3.0],
        'cpc': [1.5],
        'conversion_rate': [0.04],
        'avg_order_value': [80]
    })
    
    prediction = predictor.predict(test_data)
    assert len(prediction) == 1
    assert prediction[0] > 0
    
    print(f"✅ Prediction test passed: ${prediction[0]:,.2f}")

def test_model_save_load():
    """Test saving and loading models"""
    print("🧪 Testing model save/load...")
    
    # Train a model
    df = generate_sample_data(n_samples=100)
    df.to_csv('test_data.csv', index=False)
    
    predictor = GMVPredictor()
    predictor.load_data('test_data.csv')
    X, y = predictor.preprocess_data()
    predictor.train_models(X, y)
    
    # Save model
    predictor.save_model('test_model.joblib')
    assert os.path.exists('test_model.joblib')
    
    # Load model
    loaded_predictor = GMVPredictor.load_model('test_model.joblib')
    assert loaded_predictor.model is not None
    assert loaded_predictor.feature_names == predictor.feature_names
    
    print("✅ Save/load test passed")

def cleanup_test_files():
    """Clean up test files"""
    files_to_remove = [
        'test_data.csv',
        'test_model.joblib',
        'correlation_matrix.png',
        'model_performance.png'
    ]
    
    for file in files_to_remove:
        if os.path.exists(file):
            os.remove(file)

def main():
    """Run all tests"""
    print("🚀 Running GMV Predictor Tests")
    print("=" * 50)
    
    try:
        test_data_generation()
        test_model_training()
        test_predictions()
        test_model_save_load()
        
        print("\n🎉 ALL TESTS PASSED!")
        print("✅ GMV Predictor is working correctly")
        
    except Exception as e:
        print(f"\n❌ TEST FAILED: {e}")
        raise
    
    finally:
        cleanup_test_files()
        print("🧹 Test files cleaned up")

if __name__ == "__main__":
    main()