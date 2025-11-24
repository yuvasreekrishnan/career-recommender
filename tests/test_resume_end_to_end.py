"""
End-to-end tests for resume processing and career recommendation.
"""

import pytest
import os
import sys
import tempfile
import pickle
import numpy as np
from unittest.mock import patch, MagicMock

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from resume_parser import parse_resume
from preprocess_resume import preprocess_resume_pdf, resume_to_features, load_artifacts

def create_mock_artifacts():
    """Create mock artifacts for testing."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import StandardScaler, LabelEncoder
    
    # Create mock TF-IDF vectorizer
    tfidf = TfidfVectorizer(max_features=100)
    sample_texts = [
        "python java javascript sql",
        "machine learning deep learning tensorflow",
        "react angular vue frontend",
        "docker kubernetes aws cloud"
    ]
    tfidf.fit(sample_texts)
    
    # Create mock scaler
    scaler = StandardScaler()
    scaler.fit(np.array([[0], [5], [10], [15]]))
    
    # Create mock label encoder
    label_encoder = LabelEncoder()
    label_encoder.fit(['Software Engineer', 'Data Scientist', 'DevOps Engineer'])
    
    # Create mock roles list
    roles_list = ['Software Engineer', 'Data Scientist', 'DevOps Engineer']
    
    return {
        'tfidf_vectorizer': tfidf,
        'scaler': scaler,
        'label_encoder': label_encoder,
        'roles_list': roles_list
    }

def test_resume_to_features():
    """Test conversion of resume data to features."""
    resume_data = {
        'skills': ['python', 'java', 'sql', 'react'],
        'years_experience': 3,
        'education': 'B.Tech',
        'location': 'Bengaluru'
    }
    
    artifacts = create_mock_artifacts()
    
    # Convert to features
    features = resume_to_features(resume_data, artifacts)
    
    # Check feature shape
    assert features.shape[0] == 1, "Should have 1 sample"
    assert features.shape[1] > 0, "Should have features"
    
    # Check that features are sparse
    from scipy import sparse
    assert sparse.issparse(features), "Features should be sparse matrix"

def test_preprocess_resume_pdf_mock():
    """Test end-to-end resume preprocessing with mocked PDF."""
    mock_text = """
    John Doe
    Software Engineer
    
    Skills: Python, Java, JavaScript, SQL, React, Docker, AWS
    Experience: 5 years of software development
    Education: B.Tech in Computer Science
    Location: Bengaluru, Karnataka
    """
    
    # Mock pdfplumber
    with patch('resume_parser.pdfplumber') as mock_pdfplumber:
        mock_pdf = MagicMock()
        mock_page = MagicMock()
        mock_page.extract_text.return_value = mock_text
        mock_pdf.pages = [mock_page]
        mock_pdfplumber.open.return_value.__enter__.return_value = mock_pdf
        
        # Create temporary file
        with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as tmp:
            tmp_path = tmp.name
        
        # Create temporary artifacts directory
        artifacts_dir = tempfile.mkdtemp()
        
        try:
            # Save mock artifacts
            artifacts = create_mock_artifacts()
            for key, value in artifacts.items():
                with open(os.path.join(artifacts_dir, f'{key}.pkl'), 'wb') as f:
                    pickle.dump(value, f)
            
            # Test preprocessing
            result = preprocess_resume_pdf(tmp_path, artifacts_dir=artifacts_dir)
            
            # Verify results
            assert 'features' in result
            assert 'resume_data' in result
            assert 'text_profile' in result
            assert 'artifacts' in result
            
            # Check features
            assert result['features'].shape[0] == 1, "Should have 1 sample"
            
            # Check resume data
            assert 'skills' in result['resume_data']
            assert 'years_experience' in result['resume_data']
            assert result['resume_data']['years_experience'] == 5
            
            # Check text profile
            assert len(result['text_profile']) > 0, "Text profile should not be empty"
            
        finally:
            # Cleanup
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            import shutil
            if os.path.exists(artifacts_dir):
                shutil.rmtree(artifacts_dir)

def test_load_artifacts_missing():
    """Test error handling for missing artifacts."""
    artifacts_dir = tempfile.mkdtemp()
    
    try:
        with pytest.raises(FileNotFoundError):
            load_artifacts(artifacts_dir=artifacts_dir)
    finally:
        import shutil
        if os.path.exists(artifacts_dir):
            shutil.rmtree(artifacts_dir)

def test_resume_skills_normalization():
    """Test that skills are normalized correctly."""
    resume_data = {
        'skills': ['pythn', 'javascrip', 'machine lerning'],  # With typos
        'years_experience': 2,
        'education': 'B.Tech',
        'location': 'Bengaluru'
    }
    
    artifacts = create_mock_artifacts()
    features = resume_to_features(resume_data, artifacts)
    
    # Should still create features even with typos
    assert features.shape[0] == 1
    assert features.shape[1] > 0

def test_resume_with_no_skills():
    """Test handling of resume with no detected skills."""
    resume_data = {
        'skills': [],  # No skills detected
        'years_experience': 0,
        'education': 'B.Tech',
        'location': 'Remote'
    }
    
    artifacts = create_mock_artifacts()
    features = resume_to_features(resume_data, artifacts)
    
    # Should still create features (empty text profile)
    assert features.shape[0] == 1
    assert features.shape[1] > 0

def test_resume_experience_edge_cases():
    """Test edge cases for experience extraction."""
    # Very high experience
    resume_data = {
        'skills': ['python', 'java'],
        'years_experience': 25,  # High experience
        'education': 'M.Tech',
        'location': 'Mumbai'
    }
    
    artifacts = create_mock_artifacts()
    features = resume_to_features(resume_data, artifacts)
    
    # Should handle high experience
    assert features.shape[0] == 1
    
    # Zero experience (fresher)
    resume_data['years_experience'] = 0
    features = resume_to_features(resume_data, artifacts)
    assert features.shape[0] == 1

if __name__ == '__main__':
    pytest.main([__file__, '-v'])


