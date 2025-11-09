"""
Unit tests for preprocessing.
"""

import pytest
import pandas as pd
import numpy as np
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from preprocess import (
    normalize_skill, normalize_skills_column,
    create_tfidf_embeddings, create_features
)

def test_normalize_skill():
    """Test skill normalization."""
    assert normalize_skill('python') == 'python'
    assert normalize_skill('pyton') == 'python'  # Typo correction
    assert normalize_skill('') == ''
    assert normalize_skill('  python  ') == 'python'

def test_normalize_skills_column():
    """Test skills column normalization."""
    df = pd.DataFrame({
        'skills': ['python, java', 'pyton, javascript', 'sql, mysql'],
        'target_role': ['Software Engineer', 'Software Engineer', 'Data Analyst']
    })
    
    df_normalized = normalize_skills_column(df, 'skills')
    assert 'skills' in df_normalized.columns
    assert len(df_normalized) == len(df)

def test_tfidf_embeddings():
    """Test TF-IDF embedding creation."""
    df = pd.DataFrame({
        'skills': ['python, java', 'python, sql', 'java, javascript'],
        'target_role': ['Software Engineer', 'Data Scientist', 'Software Engineer']
    })
    
    embeddings, vectorizer = create_tfidf_embeddings(df, 'skills', max_features=10)
    assert embeddings.shape[0] == len(df)
    assert embeddings.shape[1] <= 10
    assert vectorizer is not None

def test_create_features():
    """Test feature creation."""
    df = pd.DataFrame({
        'skills': ['python, java', 'python, sql'],
        'years_experience': [2, 3],
        'education_level': ['Bachelor', 'Master'],
        'industry': ['Technology', 'Finance'],
        'is_fresher': [False, False],
        'salary': [80000, 90000]
    })
    
    tfidf_embeddings = np.random.rand(len(df), 10)
    features = create_features(df, tfidf_embeddings)
    
    assert features.shape[0] == len(df)
    assert features.shape[1] > 0

if __name__ == '__main__':
    pytest.main([__file__, '-v'])

