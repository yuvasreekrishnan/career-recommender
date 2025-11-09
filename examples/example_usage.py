"""
Example script showing how to use the career recommendation system programmatically.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

import pandas as pd
import pickle
from train import HybridCareerRecommender
from preprocess import normalize_skills_column, create_features, create_tfidf_embeddings

def main():
    """Example usage of the career recommendation system."""
    
    # Load artifacts
    artifacts_dir = 'artifacts'
    
    print("Loading model artifacts...")
    with open(os.path.join(artifacts_dir, 'model.pkl'), 'rb') as f:
        model = pickle.load(f)
    
    with open(os.path.join(artifacts_dir, 'tfidf_vectorizer.pkl'), 'rb') as f:
        tfidf_vectorizer = pickle.load(f)
    
    with open(os.path.join(artifacts_dir, 'label_encoder.pkl'), 'rb') as f:
        label_encoder = pickle.load(f)
    
    print("Model loaded successfully!\n")
    
    # Example 1: Data Science Aspirant
    print("=" * 60)
    print("Example 1: Data Science Aspirant")
    print("=" * 60)
    
    df = pd.DataFrame({
        'skills': ['python, machine learning, sql, pandas, numpy, tensorflow'],
        'years_experience': [3],
        'education_level': ['Master'],
        'industry': ['Technology'],
        'location': ['San Francisco'],
        'is_fresher': [False],
        'salary': [0]
    })
    
    # Normalize skills
    df = normalize_skills_column(df, 'skills')
    
    # Create embeddings
    tfidf_embeddings, _ = create_tfidf_embeddings(
        df, 'skills', 
        max_features=tfidf_vectorizer.max_features
    )
    
    # Create features
    features = create_features(df, tfidf_embeddings)
    
    # Get recommendations
    predictions = model.predict(features, df['skills'].tolist(), top_k=5)
    probabilities = model.predict_proba(features, df['skills'].tolist())
    
    print("\nTop 5 Recommendations:")
    for i, role in enumerate(predictions[0], 1):
        role_idx = label_encoder.transform([role])[0]
        prob = probabilities[0][role_idx]
        print(f"  {i}. {role} (Confidence: {prob:.2%})")
    
    # Get top contributing skills
    target_role = predictions[0][0]
    top_skills = model.get_top_contributing_skills(
        df['skills'].iloc[0], 
        target_role, 
        top_n=5
    )
    
    print(f"\nTop contributing skills for {target_role}:")
    for skill, score in top_skills:
        print(f"  - {skill}: {score:.4f}")
    
    # Example 2: Career Changer
    print("\n" + "=" * 60)
    print("Example 2: Career Changer")
    print("=" * 60)
    
    df2 = pd.DataFrame({
        'skills': ['python, sql, excel, analytics, business analysis'],
        'years_experience': [5],
        'education_level': ['Bachelor'],
        'industry': ['Finance'],
        'location': ['New York'],
        'is_fresher': [False],
        'salary': [0]
    })
    
    df2 = normalize_skills_column(df2, 'skills')
    tfidf_embeddings2, _ = create_tfidf_embeddings(
        df2, 'skills', 
        max_features=tfidf_vectorizer.max_features
    )
    features2 = create_features(df2, tfidf_embeddings2)
    
    predictions2 = model.predict(features2, df2['skills'].tolist(), top_k=3)
    probabilities2 = model.predict_proba(features2, df2['skills'].tolist())
    
    print("\nTop 3 Recommendations:")
    for i, role in enumerate(predictions2[0], 1):
        role_idx = label_encoder.transform([role])[0]
        prob = probabilities2[0][role_idx]
        print(f"  {i}. {role} (Confidence: {prob:.2%})")

if __name__ == '__main__':
    main()

