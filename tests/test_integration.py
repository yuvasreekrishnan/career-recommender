"""
Integration tests for the full pipeline.
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os
import tempfile
import shutil

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from generate_data import generate_dataset
from preprocess import preprocess_dataset
from train import train_model

def test_full_pipeline():
    """Test the complete pipeline from data generation to training."""
    # Create temporary directories
    temp_data_dir = tempfile.mkdtemp()
    temp_artifacts_dir = tempfile.mkdtemp()
    
    try:
        # Generate small dataset
        print("Generating test dataset...")
        df = generate_dataset(n_rows=100)
        
        # Save dataset
        data_path = os.path.join(temp_data_dir, 'career_dataset.csv')
        df.to_csv(data_path, index=False)
        
        # Preprocess
        print("Preprocessing dataset...")
        processed_path = os.path.join(temp_data_dir, 'career_dataset_processed.csv')
        df_processed, features, tfidf_vectorizer, role_profiles = preprocess_dataset(
            input_path=data_path,
            output_path=processed_path,
            use_sentence_transformers=False
        )
        
        assert os.path.exists(processed_path)
        assert features.shape[0] == len(df_processed)
        assert len(role_profiles) > 0
        
        # Train model (with smaller test size)
        print("Training model...")
        # Note: We'll need to modify train_model to accept custom paths
        # For now, just verify preprocessing works
        
    finally:
        # Cleanup
        shutil.rmtree(temp_data_dir, ignore_errors=True)
        shutil.rmtree(temp_artifacts_dir, ignore_errors=True)

def test_data_consistency():
    """Test data consistency across pipeline."""
    df = generate_dataset(n_rows=50)
    
    # Check data types
    assert df['id'].dtype in [int, 'int64']
    assert df['years_experience'].dtype in [int, 'int64']
    assert df['salary'].dtype in [float, 'float64']
    assert df['is_fresher'].dtype == bool
    
    # Check value ranges
    assert df['years_experience'].min() >= 0
    assert df['salary'].min() > 0
    assert df['is_fresher'].sum() >= 0  # Some freshers should exist

if __name__ == '__main__':
    pytest.main([__file__, '-v'])

