# src/preprocess.py
"""
Lightweight preprocessing module using TF-IDF (no sentence-transformers / torch).
Provides:
 - preprocess_dataset(csv_path)
 - create_tfidf_embeddings(texts, max_features=5000)
 - create_role_profiles(df, tfidf_vectorizer)
 - create_features(df, tfidf_vectorizer=None)
 - basic skill normalization (alias mapping)
"""

import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from scipy import sparse

# Skill normalization map for Indian dataset (handles typos, aliases, variations)
SKILL_NORMALIZATIONS = {
    # Python variations
    'pyton': 'python', 'pythn': 'python', 'python3': 'python', 'python programming': 'python',
    # Java variations
    'java programming': 'java', 'java development': 'java',
    # JavaScript variations
    'js': 'javascript', 'javascript programming': 'javascript', 'javascrip': 'javascript',
    # Database variations
    'mysql': 'sql', 'postgresql': 'sql', 'database': 'sql', 'databases': 'sql', 'databse': 'sql',
    # Machine Learning variations
    'ml': 'machine learning', 'machine-learning': 'machine learning', 'ml algorithms': 'machine learning',
    'machine lerning': 'machine learning',
    # Docker variations
    'docker containers': 'docker', 'dockerization': 'docker', 'dockr': 'docker',
    # AWS variations
    'amazon web services': 'aws', 'amazon aws': 'aws',
    # React variations
    'react.js': 'react', 'reactjs': 'react', 'react framework': 'react', 'reac': 'react',
    # Agile variations
    'agile methodology': 'agile', 'agile development': 'agile',
    # API variations
    'rest api': 'restapi', 'rest-api': 'restapi',
    # CI/CD variations
    'ci/cd': 'cicd', 'ci cd': 'cicd',
    # Management variations
    'managment': 'management',
    # Kubernetes variations
    'kubernete': 'kubernetes',
    # Spring Boot (common in Indian market)
    'spring boot': 'springboot', 'springboot': 'springboot',
    # Indian-specific terms
    'tally': 'tally', 'sap': 'sap'
}

def normalize_text(s: str) -> str:
    """Lowercase, remove special chars, normalize aliases and return cleaned token string."""
    if pd.isna(s):
        return ""
    s = str(s).lower()
    # replace separators with space
    s = s.replace(",", " ").replace(";", " ").replace("/", " ")
    # expand aliases
    for k, v in SKILL_NORMALIZATIONS.items():
        s = s.replace(k, v)
    # strip non-alphanumeric (keep + -)
    s = re.sub(r"[^a-z0-9\s\+\-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s

def normalize_skills_column(df: pd.DataFrame, column: str = 'skills') -> pd.DataFrame:
    """Normalize skills column and return DataFrame with normalized skills."""
    df = df.copy()
    df[column] = df[column].fillna('').astype(str).apply(normalize_text)
    return df

def create_text_profile(skills: str, interests: str = "") -> str:
    """Create a text profile from skills and interests."""
    skills_norm = normalize_text(skills)
    interests_norm = normalize_text(interests)
    return (skills_norm + " " + interests_norm).strip()

def preprocess_dataset(csv_path="data/indian_synthetic_dataset.csv", save_clean=False):
    """
    Load CSV, basic cleaning, and create a combined text_profile column.
    Returns cleaned DataFrame.
    """
    df = pd.read_csv(csv_path)
    # Basic fills and safe column handling
    df['skills'] = df.get('skills', '').fillna('').astype(str)
    df['interests'] = df.get('interests', '').fillna('').astype(str)
    # accept either years_experience or experience
    if 'years_experience' in df.columns:
        df['years_experience'] = df['years_experience'].fillna(0).astype(float)
    else:
        df['years_experience'] = df.get('experience', 0)
        df['years_experience'] = df['years_experience'].fillna(0).astype(float)
    df['education_level'] = df.get('education_level', 'Unknown').fillna('Unknown').astype(str)
    df['target_role'] = df.get('target_role', 'Other').fillna('Other').astype(str)
    df['location'] = df.get('location', '').fillna('').astype(str)

    # Normalize and join skills/interests
    df['skills_norm'] = df['skills'].apply(normalize_text)
    df['interests_norm'] = df['interests'].apply(normalize_text)
    df['text_profile'] = (df['skills_norm'] + " " + df['interests_norm']).str.strip()

    # derive is_fresher if absent
    if 'is_fresher' not in df.columns:
        df['is_fresher'] = (df['years_experience'] <= 1).astype(int)

    if save_clean:
        out = "data/indian_synthetic_dataset_cleaned.csv"
        df.to_csv(out, index=False)
        print("Saved cleaned dataset to", out)
    return df

def create_tfidf_embeddings(texts, max_features=5000, ngram_range=(1,2)):
    """
    Fit a TF-IDF vectorizer on texts and return (vectorizer, tfidf_matrix).
    tfidf_matrix is a sparse csr_matrix.
    """
    tfidf = TfidfVectorizer(max_features=max_features, ngram_range=ngram_range)
    tfidf_matrix = tfidf.fit_transform(texts)
    return tfidf, tfidf_matrix

def create_role_profiles(df, tfidf_vectorizer):
    """
    Compute a mean TF-IDF vector per role (content-based role profile).
    Returns (role_matrix (ndarray), roles_list)
    """
    X_text = tfidf_vectorizer.transform(df['text_profile'].fillna(''))
    roles = sorted(df['target_role'].unique())
    role_profiles = []
    for r in roles:
        mask = df['target_role'] == r
        if mask.sum() == 0:
            role_profiles.append(np.zeros(X_text.shape[1], dtype=float))
        else:
            subset = X_text[mask.values]
            mean_vec = np.asarray(subset.mean(axis=0)).ravel()
            role_profiles.append(mean_vec)
    role_matrix = np.vstack(role_profiles)
    return role_matrix, roles

def create_features(df, tfidf_vectorizer=None, scaler=None):
    """
    Build combined feature matrix (text TF-IDF + scaled numeric features).
    Returns X (sparse matrix), y (encoded labels), and artifact objects (tfidf_vectorizer, scaler, label_encoder, roles)
    """
    # Text TF-IDF
    if tfidf_vectorizer is None:
        tfidf_vectorizer, X_text = create_tfidf_embeddings(df['text_profile'].fillna(''))
    else:
        X_text = tfidf_vectorizer.transform(df['text_profile'].fillna(''))
    # Numeric features: years_experience
    num = df[['years_experience']].fillna(0).astype(float).values
    if scaler is None:
        scaler = StandardScaler()
        num_scaled = scaler.fit_transform(num)
    else:
        num_scaled = scaler.transform(num)
    num_sparse = sparse.csr_matrix(num_scaled)
    # Combine
    X = sparse.hstack([X_text, num_sparse], format='csr')
    # Labels
    le = LabelEncoder()
    y = le.fit_transform(df['target_role'].astype(str))
    roles = list(le.classes_)
    return X, y, tfidf_vectorizer, scaler, le, roles

if __name__ == "__main__":
    # quick local test when run directly
    import os
    csv = "data/indian_synthetic_dataset.csv"
    if not os.path.exists(csv):
        print("Dataset not found at", csv)
        print("Please run: python src/generate_indian_data.py")
    else:
        df = preprocess_dataset(csv, save_clean=False)
        print("Loaded df shape:", df.shape)
        tfidf, X_text = create_tfidf_embeddings(df['text_profile'].fillna(''))
        print("TF-IDF shape:", X_text.shape)
        role_matrix, roles = create_role_profiles(df, tfidf)
        print("Role matrix shape:", role_matrix.shape)
