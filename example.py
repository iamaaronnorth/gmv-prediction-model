#!/usr/bin/env python3
"""
GMV Prediction Example
======================

Simple example showing how to use the GMV predictor.
"""

import pandas as pd
from gmv_predictor import GMVPredictor, generate_sample_data

def main():
    print("🚀 GMV Prediction Example")
    print("=" * 50)
    
    # 1. Generate sample data
    print("📊 Generating sample campaign data...")
    sample_df = generate_sample_data(n_samples=500)
    print(f"✅ Generated {len(sample_df)} sample campaigns")
    
    # 2. Initialize and train model
    print("\n🤖 Training GMV prediction model...")
    predictor = GMVPredictor()
    predictor.load_data('sample_campaign_data.csv')
    
    # Quick data exploration
    print(f"📈 Data shape: {predictor.df.shape}")
    print(f"📊 GMV range: ${predictor.df['gmv'].min():,.0f} - ${predictor.df['gmv'].max():,.0f}")
    
    # Preprocess and train
    X, y = predictor.preprocess_data()
    results = predictor.train_models(X, y)
    
    # Save model
    predictor.save_model('example_model.joblib')
    
    # 3. Make sample predictions
    print("\n🔮 Making sample predictions...")
    
    # Create some test campaigns
    test_campaigns = pd.DataFrame({
        'campaign_type': ['Email', 'Social', 'Display'],
        'budget': [10000, 15000, 20000],
        'duration_days': [30, 45, 60],
        'audience_size': [25000, 50000, 75000],
        'ctr_percent': [3.5, 2.8, 1.2],
        'cpc': [1.2, 1.8, 2.5],
        'conversion_rate': [0.05, 0.04, 0.03],
        'avg_order_value': [75, 95, 120]
    })
    
    predictions = predictor.predict(test_campaigns)
    
    print("\n📊 PREDICTION RESULTS:")
    print("-" * 40)
    for i, (_, campaign) in enumerate(test_campaigns.iterrows()):
        print(f"Campaign {i+1} ({campaign['campaign_type']}):")
        print(f"  Budget: ${campaign['budget']:,}")
        print(f"  Predicted GMV: ${predictions[i]:,.2f}")
        print(f"  ROI: {(predictions[i] / campaign['budget']):.2f}x")
        print()
    
    print(f"💰 Total Predicted GMV: ${sum(predictions):,.2f}")
    print(f"💸 Total Budget: ${test_campaigns['budget'].sum():,}")
    print(f"📈 Overall ROI: {(sum(predictions) / test_campaigns['budget'].sum()):.2f}x")
    
    # 4. Show model performance
    print("\n🎯 MODEL PERFORMANCE:")
    print("-" * 40)
    best_model_name = max(results.keys(), key=lambda x: results[x]['r2'])
    best_result = results[best_model_name]
    
    print(f"Best Model: {best_model_name}")
    print(f"R² Score: {best_result['r2']:.3f}")
    print(f"RMSE: ${best_result['rmse']:,.2f}")
    print(f"MAE: ${best_result['mae']:,.2f}")
    
    print("\n✅ Example completed successfully!")
    print("📁 Files created:")
    print("  - sample_campaign_data.csv")
    print("  - example_model.joblib") 
    print("  - correlation_matrix.png")
    print("  - model_performance.png")

if __name__ == "__main__":
    main()