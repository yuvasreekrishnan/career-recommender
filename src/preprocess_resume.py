"""
Resume preprocessor for converting parsed resume data into model features.
Uses existing artifacts (TF-IDF vectorizer, scaler) to create feature vectors.
"""

import pickle
import os
import numpy as np
from scipy import sparse
from typing import Dict, List, Optional

from preprocess import normalize_text, create_text_profile
from resume_parser import parse_resume

def load_artifacts(artifacts_dir: str = 'artifacts'):
    """Load required artifacts for feature extraction."""
    artifacts = {}
    
    artifact_files = {
        'tfidf_vectorizer': 'tfidf_vectorizer.pkl',
        'scaler': 'scaler.pkl',
        'label_encoder': 'label_encoder.pkl',
        'roles_list': 'roles_list.pkl'
    }
    
    for key, filename in artifact_files.items():
        path = os.path.join(artifacts_dir, filename)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Artifact not found: {path}")
        
        with open(path, 'rb') as f:
            artifacts[key] = pickle.load(f)
    
    return artifacts

def resume_to_features(resume_data: Dict, artifacts: Dict) -> sparse.csr_matrix:
    """
    Convert parsed resume data into feature vector compatible with training data.
    
    Args:
        resume_data: Dictionary from parse_resume() with keys: skills, years_experience, education, location
        artifacts: Dictionary of loaded artifacts (tfidf_vectorizer, scaler, etc.)
        
    Returns:
        Sparse feature matrix (1 sample)
    """
    # Extract components
    skills_list = resume_data.get('skills', [])
    years_experience = resume_data.get('years_experience', 0)
    
    # Convert skills list to string (comma-separated)
    skills_str = ', '.join(skills_list) if skills_list else ''
    
    # Create text profile (skills + interests)
    # For resume, we only have skills, so interests will be empty
    interests_str = ''  # Resumes typically don't have explicit interests
    text_profile = create_text_profile(skills_str, interests_str)
    
    # Transform text using TF-IDF vectorizer
    tfidf_vectorizer = artifacts['tfidf_vectorizer']
    X_text = tfidf_vectorizer.transform([text_profile])
    
    # Scale numeric features (years_experience)
    scaler = artifacts['scaler']
    num_features = np.array([[years_experience]], dtype=float)
    num_scaled = scaler.transform(num_features)
    num_sparse = sparse.csr_matrix(num_scaled)
    
    # Combine text and numeric features
    X = sparse.hstack([X_text, num_sparse], format='csr')
    
    return X

def preprocess_resume_pdf(pdf_path: str, artifacts_dir: str = 'artifacts') -> Dict:
    """
    Complete pipeline: parse PDF resume and convert to features.
    
    Args:
        pdf_path: Path to PDF resume file
        artifacts_dir: Directory containing model artifacts
        
    Returns:
        Dictionary with:
            - features: Sparse feature matrix
            - resume_data: Parsed resume information
            - text_profile: Normalized text profile
    """
    # Parse resume
    resume_data = parse_resume(pdf_path)
    
    # Load artifacts
    artifacts = load_artifacts(artifacts_dir)
    
    # Convert to features
    features = resume_to_features(resume_data, artifacts)
    
    # Create text profile for content-based matching
    skills_str = ', '.join(resume_data.get('skills', []))
    text_profile = create_text_profile(skills_str, '')
    
    return {
        'features': features,
        'resume_data': resume_data,
        'text_profile': text_profile,
        'artifacts': artifacts
    }

if __name__ == '__main__':
    # Test the preprocessor
    import sys
    if len(sys.argv) > 1:
        pdf_path = sys.argv[1]
        try:
            result = preprocess_resume_pdf(pdf_path)
            print("Resume Preprocessing Results:")
            print("=" * 60)
            print(f"Features shape: {result['features'].shape}")
            print(f"Skills: {', '.join(result['resume_data']['skills'])}")
            print(f"Years of Experience: {result['resume_data']['years_experience']}")
            print(f"Education: {result['resume_data']['education']}")
            print(f"Location: {result['resume_data']['location']}")
            print(f"\nText Profile: {result['text_profile'][:200]}...")
        except Exception as e:
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()
    else:
        print("Usage: python preprocess_resume.py <path_to_resume.pdf>")


