import os
import pandas as pd
import numpy as np
import torch
import joblib
import warnings
from urllib.parse import urlparse
import tldextract

import config
from models import get_dl_models, FinetunedBERT
from feature_extraction import get_lexical_features, get_whois_features, get_ssl_features

warnings.filterwarnings('ignore')


class PhishingURLPredictor:
    """
    Ensemble predictor that loads all trained models and averages their predictions
    to estimate the probability of a URL being phishing or normal.
    """
    
    def __init__(self, models_dir=None):
        if models_dir is None:
            models_dir = config.MODELS_DIR
        
        self.models_dir = models_dir
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Storage for loaded models
        self.ml_models = {}
        self.dl_models = {}
        self.dl_scaler = None
        self.bert_model = None
        
        # Load all models
        self._load_models()
        
    def _load_models(self):
        """Load all trained models from the models directory"""
        print("Loading models...")
        
        # Load ML models (Logistic, SVM, XGBoost)
        ml_model_names = ['xgboost']
        for name in ml_model_names:
            model_path = os.path.join(self.models_dir, f"{name}.joblib")
            if os.path.exists(model_path):
                self.ml_models[name] = joblib.load(model_path)
                print(f"✓ Loaded {name} model")
            else:
                print(f"✗ Warning: {name} model not found at {model_path}")
        
        # Load DL scaler
        scaler_path = os.path.join(self.models_dir, "dl_scaler.pkl")
        if os.path.exists(scaler_path):
            self.dl_scaler = joblib.load(scaler_path)
            print("✓ Loaded DL scaler")
        else:
            print(f"✗ Warning: DL scaler not found at {scaler_path}")
        
        # Load DL models (Attention BLSTM, RCNN)
        if self.dl_scaler is not None:
            # Get input dimension from scaler
            input_dim = self.dl_scaler.n_features_in_
            dl_model_dict = get_dl_models(input_dim)
            
            for name, model_template in dl_model_dict.items():
                model_path = os.path.join(self.models_dir, f"{name}.pt")
                if os.path.exists(model_path):
                    model_template.load_state_dict(torch.load(model_path, map_location=self.device))
                    model_template.to(self.device)
                    model_template.eval()
                    self.dl_models[name] = model_template
                    print(f"✓ Loaded {name} model")
                else:
                    print(f"✗ Warning: {name} model not found at {model_path}")
        
        # Load BERT model
        # bert_path = os.path.join(config.BASE_DIR, 'finetuned_bert')
        # if os.path.exists(bert_path):
        #     try:
        #         self.bert_model = FinetunedBERT(bert_path)
        #         print("✓ Loaded BERT model")
        #     except Exception as e:
        #         print(f"✗ Warning: Could not load BERT model: {e}")
        # else:
        #     print(f"✗ Warning: BERT model not found at {bert_path}")
        
        print(f"\nTotal models loaded: {len(self.ml_models) + len(self.dl_models) + (1 if self.bert_model else 0)}")
    
    def extract_features(self, url):
        """Extract all features from a URL"""
        # Initialize caches
        whois_cache = {}
        ssl_cache = {}
        
        # Parse URL
        try:
            if not (url.startswith('http://') or url.startswith('https://')):
                url_for_parse = 'http://' + url
            else:
                url_for_parse = url
                
            parsed_url = urlparse(url_for_parse)
            hostname = parsed_url.hostname if parsed_url.hostname else ''
            
            ext = tldextract.extract(url_for_parse)
            registrable_domain = f"{ext.domain}.{ext.suffix}"
        except Exception:
            hostname = ''
            registrable_domain = ''
        
        # Extract lexical features
        lexical_features = get_lexical_features(url)
        
        # Extract WHOIS features
        whois_features = {}
        if registrable_domain:
            whois_features = get_whois_features(registrable_domain, whois_cache)
        else:
            whois_features = {
                'domain_age_days': -1,
                'domain_lifespan_days': -1,
                'days_since_domain_update': -1,
                'registrar_name': 'N/A',
            }
        
        # Extract SSL features
        ssl_features = {}
        if hostname:
            ssl_features = get_ssl_features(hostname, ssl_cache)
        else:
            ssl_features = {
                'cert_age_days': -1,
                'cert_validity_days': -1,
                'cert_issuer_cn': 'N/A',
                'cert_subject_cn': 'N/A',
                'ssl_protocol_version': 'N/A',
                'cert_has_valid_hostname': 0,
            }
        
        # Combine all features
        all_features = {**lexical_features, **whois_features, **ssl_features}
        
        return all_features
    
    def predict_proba(self, url):
        """
        Predict the probability that a URL is phishing.
        Returns the average probability across all models.
        
        Args:
            url (str): The URL to classify
            
        Returns:
            dict: Dictionary containing:
                - 'url': The input URL
                - 'phishing_probability': Average probability (0-1) that URL is phishing
                - 'prediction': 'Phishing' if probability > 0.5, else 'Normal'
                - 'model_predictions': Individual predictions from each model
        """
        print(f"\nAnalyzing URL: {url}")
        print("=" * 80)
        
        # Extract features
        print("Extracting features...")
        features = self.extract_features(url)
        
        # Create DataFrame for ML models
        feature_df = pd.DataFrame([features])
        
        # Prepare features for different model types
        ml_features = feature_df[config.NUMERICAL_FEATURES + config.CATEGORICAL_FEATURES]
        dl_features = feature_df[config.NUMERICAL_FEATURES].fillna(-1).values
        
        # Storage for individual model predictions
        model_predictions = {}
        probabilities = []
        
        # Get predictions from ML models
        print("\nGetting predictions from ML models...")
        for name, model in self.ml_models.items():
            try:
                proba = model.predict_proba(ml_features)[0]
                # proba[1] is the probability of class 1 (phishing)
                phishing_prob =1-proba[1]
                probabilities.append(phishing_prob)
                model_predictions[name] = phishing_prob
                print(f"  {name}: {phishing_prob:.4f}")
            except Exception as e:
                print(f"  {name}: Error - {e}")
        
        # Get predictions from DL models
        # if self.dl_scaler is not None and len(self.dl_models) > 0:
        #     print("\nGetting predictions from DL models...")
        #     dl_features_scaled = self.dl_scaler.transform(dl_features)
        #     dl_tensor = torch.tensor(dl_features_scaled, dtype=torch.float32).to(self.device)
            
        #     for name, model in self.dl_models.items():
        #         try:
        #             with torch.no_grad():
        #                 output = model(dl_tensor)
        #                 phishing_prob = 1-output.item()
        #                 probabilities.append(phishing_prob)
        #                 model_predictions[name] = phishing_prob
        #                 print(f"  {name}: {phishing_prob:.4f}")
        #         except Exception as e:
        #             print(f"  {name}: Error - {e}")
        
        # Get prediction from BERT model
        # if self.bert_model is not None:
        #     print("\nGetting prediction from BERT model...")
        #     try:
        #         proba = self.bert_model.predict_proba(url)
        #         # proba[0][1] is the probability of class 1 (phishing)
        #         phishing_prob = proba[0][1]
        #         probabilities.append(phishing_prob)
        #         model_predictions['bert'] = phishing_prob
        #         print(f"  bert: {phishing_prob:.4f}")
        #     except Exception as e:
        #         print(f"  bert: Error - {e}")
        
        # Calculate average probability
        if len(probabilities) == 0:
            raise ValueError("No models were able to make predictions. Please ensure models are trained and saved.")
        
        avg_probability = np.mean(probabilities)
        prediction = 'Phishing' if avg_probability > 0.6 else 'Normal'
        
        # Print results
        print("\n" + "=" * 80)
        print(f"FINAL RESULT:")
        print(f"  Average Phishing Probability: {avg_probability:.4f}")
        print(f"  Prediction: {prediction}")
        print("=" * 80)
        
        return {
            'url': url,
            'phishing_probability': avg_probability,
            'prediction': prediction,
            'model_predictions': model_predictions
        }
    
    def predict_batch(self, urls):
        """
        Predict probabilities for multiple URLs
        
        Args:
            urls (list): List of URLs to classify
            
        Returns:
            list: List of prediction dictionaries
        """
        results = []
        for url in urls:
            try:
                result = self.predict_proba(url)
                results.append(result)
            except Exception as e:
                print(f"Error processing {url}: {e}")
                results.append({
                    'url': url,
                    'phishing_probability': None,
                    'prediction': 'Error',
                    'error': str(e)
                })
        return results


def main():
    """Main function for command-line usage"""
    import sys
    
    # Initialize predictor
    predictor = PhishingURLPredictor()
    
    # Check if URL provided as command-line argument
    if len(sys.argv) >= 2:
        # Use URL from command line
        url = sys.argv[1]
    else:
        # Interactive mode - prompt for URL
        print("\n" + "="*80)
        print("PHISHING URL DETECTOR - Interactive Mode")
        print("="*80)
        print("\nUsage: python predictURL.py <url>")
        print("Example: python predictURL.py https://example.com")
        print("\nOr enter URLs interactively below (type 'quit' or 'exit' to stop):\n")
        
        while True:
            try:
                url = input("Enter URL to analyze: ").strip()
                
                # Check for exit commands
                if url.lower() in ['quit', 'exit', 'q']:
                    print("\nExiting...")
                    break
                
                # Skip empty inputs
                if not url:
                    print("Please enter a valid URL.")
                    continue
                
                # Make prediction
                result = predictor.predict_proba(url)
                
                # Display detailed results
                print("\nDetailed Model Predictions:")
                for model_name, prob in result['model_predictions'].items():
                    print(f"  {model_name:20s}: {prob:.4f}")
                print()
                
            except KeyboardInterrupt:
                print("\n\nExiting...")
                break
            except Exception as e:
                print(f"\nError: {e}\n")
        
        return
    
    # Single URL mode (from command line)
    result = predictor.predict_proba(url)
    
    # Display detailed results
    print("\nDetailed Model Predictions:")
    for model_name, prob in result['model_predictions'].items():
        print(f"  {model_name:20s}: {prob:.4f}")


if __name__ == "__main__":
    main()
