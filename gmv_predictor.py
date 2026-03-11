#!/usr/bin/env python3
"""
GMV Prediction Model for Support Campaigns
==========================================

A machine learning model to predict Gross Merchandise Value (GMV) 
for support campaigns using regression analysis.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import warnings
warnings.filterwarnings('ignore')

class GMVPredictor:
    def __init__(self):
        self.model = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_names = []
        
    def load_data(self, csv_path):
        """Load and validate CSV data"""
        try:
            self.df = pd.read_csv(csv_path)
            print(f"✅ Data loaded successfully: {self.df.shape[0]} rows, {self.df.shape[1]} columns")
            print(f"📊 Columns: {list(self.df.columns)}")
            return self.df
        except Exception as e:
            print(f"❌ Error loading data: {e}")
            return None
    
    def explore_data(self):
        """Perform exploratory data analysis"""
        print("\n📈 DATA EXPLORATION")
        print("=" * 40)
        print(self.df.info())
        print(f"\n📊 Statistical Summary:")
        print(self.df.describe())
        
        # Check for missing values
        missing = self.df.isnull().sum()
        if missing.any():
            print(f"\n⚠️ Missing Values:")
            print(missing[missing > 0])
        
        # Plot correlation matrix if GMV column exists
        if 'gmv' in self.df.columns.str.lower():
            plt.figure(figsize=(10, 8))
            numeric_cols = self.df.select_dtypes(include=[np.number]).columns
            sns.heatmap(self.df[numeric_cols].corr(), annot=True, cmap='coolwarm', center=0)
            plt.title('Feature Correlation Matrix')
            plt.tight_layout()
            plt.savefig('correlation_matrix.png', dpi=300, bbox_inches='tight')
            plt.show()
    
    def preprocess_data(self, target_column='gmv'):
        """Preprocess data for modeling"""
        print(f"\n🔧 PREPROCESSING DATA")
        print("=" * 40)
        
        # Find target column (case-insensitive)
        target_col = None
        for col in self.df.columns:
            if target_column.lower() in col.lower():
                target_col = col
                break
        
        if target_col is None:
            print(f"❌ Target column '{target_column}' not found!")
            print(f"Available columns: {list(self.df.columns)}")
            return None, None
        
        # Separate features and target
        X = self.df.drop(columns=[target_col])
        y = self.df[target_col]
        
        # Handle categorical variables
        categorical_cols = X.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))
            self.label_encoders[col] = le
        
        # Handle missing values
        X = X.fillna(X.median())
        
        self.feature_names = list(X.columns)
        print(f"✅ Features prepared: {self.feature_names}")
        print(f"🎯 Target variable: {target_col}")
        
        return X, y
    
    def train_models(self, X, y):
        """Train multiple regression models and select the best"""
        print(f"\n🤖 TRAINING MODELS")
        print("=" * 40)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Define models
        models = {
            'Linear Regression': LinearRegression(),
            'Ridge Regression': Ridge(alpha=1.0),
            'Lasso Regression': Lasso(alpha=1.0),
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
            'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
        }
        
        results = {}
        
        for name, model in models.items():
            # Train model
            if 'Forest' in name or 'Boosting' in name:
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
            else:
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
            
            # Calculate metrics
            mae = mean_absolute_error(y_test, y_pred)
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            r2 = r2_score(y_test, y_pred)
            
            results[name] = {
                'model': model,
                'mae': mae,
                'rmse': rmse,
                'r2': r2,
                'predictions': y_pred
            }
            
            print(f"{name}:")
            print(f"  MAE: ${mae:,.2f}")
            print(f"  RMSE: ${rmse:,.2f}")
            print(f"  R²: {r2:.3f}")
            print()
        
        # Select best model (highest R²)
        best_model_name = max(results.keys(), key=lambda x: results[x]['r2'])
        self.model = results[best_model_name]['model']
        
        print(f"🏆 Best Model: {best_model_name} (R² = {results[best_model_name]['r2']:.3f})")
        
        # Store test results for visualization
        self.X_test = X_test
        self.y_test = y_test
        self.y_pred = results[best_model_name]['predictions']
        
        return results
    
    def visualize_results(self):
        """Create visualizations of model performance"""
        print(f"\n📊 GENERATING VISUALIZATIONS")
        print("=" * 40)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 1. Actual vs Predicted
        axes[0, 0].scatter(self.y_test, self.y_pred, alpha=0.6)
        axes[0, 0].plot([self.y_test.min(), self.y_test.max()], 
                       [self.y_test.min(), self.y_test.max()], 'r--', lw=2)
        axes[0, 0].set_xlabel('Actual GMV')
        axes[0, 0].set_ylabel('Predicted GMV')
        axes[0, 0].set_title('Actual vs Predicted GMV')
        
        # 2. Residuals plot
        residuals = self.y_test - self.y_pred
        axes[0, 1].scatter(self.y_pred, residuals, alpha=0.6)
        axes[0, 1].axhline(y=0, color='r', linestyle='--')
        axes[0, 1].set_xlabel('Predicted GMV')
        axes[0, 1].set_ylabel('Residuals')
        axes[0, 1].set_title('Residuals Plot')
        
        # 3. Feature importance (if available)
        if hasattr(self.model, 'feature_importances_'):
            importances = self.model.feature_importances_
            feature_imp = pd.DataFrame({
                'feature': self.feature_names,
                'importance': importances
            }).sort_values('importance', ascending=True)
            
            axes[1, 0].barh(feature_imp['feature'], feature_imp['importance'])
            axes[1, 0].set_xlabel('Feature Importance')
            axes[1, 0].set_title('Feature Importance')
        else:
            axes[1, 0].text(0.5, 0.5, 'Feature importance not available\nfor this model type', 
                           ha='center', va='center', transform=axes[1, 0].transAxes)
            axes[1, 0].set_title('Feature Importance')
        
        # 4. Distribution of residuals
        axes[1, 1].hist(residuals, bins=30, alpha=0.7, edgecolor='black')
        axes[1, 1].set_xlabel('Residuals')
        axes[1, 1].set_ylabel('Frequency')
        axes[1, 1].set_title('Distribution of Residuals')
        
        plt.tight_layout()
        plt.savefig('model_performance.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Visualizations saved: model_performance.png")
    
    def predict(self, new_data):
        """Make predictions on new data"""
        if self.model is None:
            print("❌ Model not trained yet!")
            return None
        
        # Preprocess new data
        for col in self.label_encoders:
            if col in new_data.columns:
                new_data[col] = self.label_encoders[col].transform(new_data[col].astype(str))
        
        # Scale if needed
        if hasattr(self.model, 'coef_'):  # Linear models
            new_data_scaled = self.scaler.transform(new_data)
            return self.model.predict(new_data_scaled)
        else:  # Tree-based models
            return self.model.predict(new_data)
    
    def save_model(self, filepath='gmv_model.joblib'):
        """Save trained model and preprocessors"""
        model_package = {
            'model': self.model,
            'scaler': self.scaler,
            'label_encoders': self.label_encoders,
            'feature_names': self.feature_names
        }
        joblib.dump(model_package, filepath)
        print(f"✅ Model saved: {filepath}")
    
    @classmethod
    def load_model(cls, filepath='gmv_model.joblib'):
        """Load a saved model"""
        predictor = cls()
        model_package = joblib.load(filepath)
        predictor.model = model_package['model']
        predictor.scaler = model_package['scaler']
        predictor.label_encoders = model_package['label_encoders']
        predictor.feature_names = model_package['feature_names']
        print(f"✅ Model loaded: {filepath}")
        return predictor

def generate_sample_data(n_samples=1000):
    """Generate sample support campaign data for demonstration"""
    np.random.seed(42)
    
    data = {
        'campaign_type': np.random.choice(['Email', 'Social', 'Display', 'Search'], n_samples),
        'budget': np.random.uniform(1000, 50000, n_samples),
        'duration_days': np.random.randint(7, 90, n_samples),
        'audience_size': np.random.randint(1000, 100000, n_samples),
        'ctr_percent': np.random.uniform(0.5, 8.0, n_samples),
        'cpc': np.random.uniform(0.1, 5.0, n_samples),
        'conversion_rate': np.random.uniform(0.01, 0.15, n_samples),
        'avg_order_value': np.random.uniform(25, 200, n_samples)
    }
    
    # Generate GMV with some realistic relationships
    gmv = (data['budget'] * data['conversion_rate'] * data['avg_order_value'] / data['cpc'] + 
           np.random.normal(0, 1000, n_samples))
    data['gmv'] = np.maximum(gmv, 0)  # Ensure non-negative GMV
    
    df = pd.DataFrame(data)
    df.to_csv('sample_campaign_data.csv', index=False)
    print(f"✅ Sample data generated: sample_campaign_data.csv ({n_samples} rows)")
    return df

def main():
    """Main execution function"""
    print("🚀 GMV PREDICTION MODEL")
    print("=" * 50)
    
    # Initialize predictor
    predictor = GMVPredictor()
    
    # Check if data file exists, otherwise generate sample data
    import os
    data_file = 'campaign_data.csv'
    if not os.path.exists(data_file):
        print(f"📄 Data file '{data_file}' not found. Generating sample data...")
        generate_sample_data()
        data_file = 'sample_campaign_data.csv'
    
    # Load and explore data
    df = predictor.load_data(data_file)
    if df is None:
        return
    
    predictor.explore_data()
    
    # Preprocess data
    X, y = predictor.preprocess_data()
    if X is None:
        return
    
    # Train models
    results = predictor.train_models(X, y)
    
    # Visualize results
    predictor.visualize_results()
    
    # Save model
    predictor.save_model('gmv_prediction_model.joblib')
    
    print("\n✅ MODEL TRAINING COMPLETE!")
    print("📦 Files generated:")
    print("  - gmv_prediction_model.joblib (trained model)")
    print("  - correlation_matrix.png (feature correlations)")
    print("  - model_performance.png (model evaluation)")
    print("\n🔮 To make predictions:")
    print("  predictor = GMVPredictor.load_model('gmv_prediction_model.joblib')")
    print("  predictions = predictor.predict(new_data)")

if __name__ == "__main__":
    main()