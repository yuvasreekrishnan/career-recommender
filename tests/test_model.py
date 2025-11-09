"""
Unit tests for model training and prediction.
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os
import tempfile
import pickle

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from train import HybridCareerRecommender
from preprocess import create_tfidf_embeddings, create_role_profiles

def test_model_initialization():
    """Test model initialization."""
    model = HybridCareerRecommender(use_content_based=True, content_weight=0.3)
    assert model is not None
    assert model.use_content_based == True
    assert model.content_weight == 0.3

def test_model_training():
    """Test model training."""
    # Create sample data
    df = pd.DataFrame({
        'skills': ['python, java', 'python, sql', 'java, javascript'] * 10,
        'years_experience': [2, 3, 1] * 10,
        'education_level': ['Bachelor', 'Master', 'Bachelor'] * 10,
        'industry': ['Technology'] * 30,
        'is_fresher': [False] * 30,
        'salary': [80000, 90000, 75000] * 10,
        'target_role': ['Software Engineer', 'Data Scientist', 'Software Engineer'] * 10
    })
    
    # Create embeddings
    tfidf_embeddings, tfidf_vectorizer = create_tfidf_embeddings(df, 'skills', max_features=20)
    role_profiles = create_role_profiles(df, tfidf_vectorizer)
    
    # Create features
    from preprocess import create_features
    features = create_features(df, tfidf_embeddings)
    
    # Train model
    model = HybridCareerRecommender(use_content_based=True, content_weight=0.3)
    model.fit(features, df['target_role'].values, df, tfidf_vectorizer, role_profiles)
    
    # Test prediction
    predictions = model.predict(features[:5], df['skills'].iloc[:5].tolist(), top_k=1)
    assert len(predictions) == 5
    
    # Test probability prediction
    probs = model.predict_proba(features[:5], df['skills'].iloc[:5].tolist())
    assert probs.shape[0] == 5
    assert probs.shape[1] > 0

def test_model_save_load():
    """Test model saving and loading."""
    # Create minimal model
    df = pd.DataFrame({
        'skills': ['python, java', 'python, sql'] * 5,
        'years_experience': [2, 3] * 5,
        'education_level': ['Bachelor'] * 10,
        'industry': ['Technology'] * 10,
        'is_fresher': [False] * 10,
        'salary': [80000] * 10,
        'target_role': ['Software Engineer', 'Data Scientist'] * 5
    })
    
    tfidf_embeddings, tfidf_vectorizer = create_tfidf_embeddings(df, 'skills', max_features=10)
    role_profiles = create_role_profiles(df, tfidf_vectorizer)
    from preprocess import create_features
    features = create_features(df, tfidf_embeddings)
    
    model = HybridCareerRecommender()
    model.fit(features, df['target_role'].values, df, tfidf_vectorizer, role_profiles)
    
    # Save and load
    with tempfile.NamedTemporaryFile(delete=False, suffix='.pkl') as f:
        temp_path = f.name
        pickle.dump(model, f)
    
    with open(temp_path, 'rb') as f:
        loaded_model = pickle.load(f)
    
    assert loaded_model is not None
    os.unlink(temp_path)

if __name__ == '__main__':
    pytest.main([__file__, '-v'])

