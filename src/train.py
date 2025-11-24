"""
Model training script for career recommendation system.
Trains a hybrid model combining LogisticRegression and content-based role profiles.
"""

import pandas as pd
import numpy as np
import pickle
import os
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from scipy import sparse
import sys

# Add src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from preprocess import preprocess_dataset, create_features, create_role_profiles

# Set random seed
np.random.seed(42)

class HybridCareerRecommender:
    """Hybrid recommender combining LogisticRegression and content-based filtering."""
    
    def __init__(self, use_content_based: bool = True, content_weight: float = 0.3):
        self.classifier = LogisticRegression(
            max_iter=1000,
            multi_class='multinomial',
            solver='lbfgs',
            random_state=42
        )
        self.scaler = None  # Will be set from create_features
        self.label_encoder = None  # Will be set from create_features
        self.tfidf_vectorizer = None
        self.role_profiles_matrix = None  # numpy array
        self.roles_list = None  # list of role names
        self.use_content_based = use_content_based
        self.content_weight = content_weight
    
    def fit(self, X: sparse.csr_matrix, y: np.ndarray, 
            tfidf_vectorizer, scaler, label_encoder, role_profiles_matrix, roles_list):
        """Train the hybrid model."""
        print("Training hybrid career recommender...")
        
        # Store components
        self.tfidf_vectorizer = tfidf_vectorizer
        self.scaler = scaler  # Store for future use in prediction
        self.label_encoder = label_encoder
        self.role_profiles_matrix = role_profiles_matrix
        self.roles_list = roles_list
        
        # Convert sparse to dense for LogisticRegression (lbfgs solver needs dense)
        # Note: X already contains scaled numeric features from create_features
        X_dense = X.toarray() if sparse.issparse(X) else X
        
        # Train classifier
        print("Training LogisticRegression classifier...")
        self.classifier.fit(X_dense, y)
        
        print("Training complete!")
    
    def predict_proba(self, X: sparse.csr_matrix, text_profiles: list = None) -> np.ndarray:
        """Predict probabilities for all classes."""
        # Convert to dense if needed
        X_dense = X.toarray() if sparse.issparse(X) else X
        
        # Get classifier probabilities
        classifier_probs = self.classifier.predict_proba(X_dense)
        
        if not self.use_content_based or text_profiles is None or self.role_profiles_matrix is None:
            return classifier_probs
        
        # Get content-based scores
        content_scores = self._get_content_scores(text_profiles)
        
        # Combine probabilities
        if content_scores is not None:
            # Softmax-like normalization
            exp_scores = np.exp(content_scores - np.max(content_scores, axis=1, keepdims=True))
            content_probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)
            
            # Weighted combination
            combined_probs = (1 - self.content_weight) * classifier_probs + \
                           self.content_weight * content_probs
            return combined_probs
        
        return classifier_probs
    
    def _get_content_scores(self, text_profiles: list) -> np.ndarray:
        """Get content-based similarity scores (robust to sparse/dense inputs)."""
        if self.tfidf_vectorizer is None or self.role_profiles_matrix is None:
            return None

        # Transform text profiles to TF-IDF
        text_tfidf = self.tfidf_vectorizer.transform(text_profiles)

        # Compute similarity (cosine-like dot product)
        dot_result = text_tfidf.dot(self.role_profiles_matrix.T)

        # If it's sparse (has toarray method), convert; otherwise leave as ndarray
        if hasattr(dot_result, "toarray"):
            scores = np.asarray(dot_result.toarray())
        else:
            scores = np.asarray(dot_result)

        return scores
    
    def predict(self, X: sparse.csr_matrix, text_profiles: list = None, top_k: int = 1) -> list:
        """Predict top-k recommendations."""
        probs = self.predict_proba(X, text_profiles)
        
        if top_k == 1:
            top_indices = np.argmax(probs, axis=1)
            predictions = self.label_encoder.inverse_transform(top_indices)
            return predictions.tolist()
        else:
            # Return top-k predictions
            top_k_indices = np.argsort(probs, axis=1)[:, -top_k:][:, ::-1]
            predictions = []
            for indices in top_k_indices:
                roles = self.label_encoder.inverse_transform(indices)
                predictions.append(roles.tolist())
            return predictions
    
    def get_top_contributing_skills(self, text_profile: str, target_role: str, top_n: int = 5) -> list:
        """Get top contributing skills for a role recommendation."""
        if self.tfidf_vectorizer is None or self.role_profiles_matrix is None:
            return []
        
        # Find role index
        if target_role not in self.roles_list:
            return []
        
        role_idx = self.roles_list.index(target_role)
        role_profile = self.role_profiles_matrix[role_idx]
        
        # Transform text profile to TF-IDF
        text_tfidf = self.tfidf_vectorizer.transform([text_profile])
        
        # Get feature names
        feature_names = self.tfidf_vectorizer.get_feature_names_out()
        
        # Compute contribution scores
        text_vec = text_tfidf.toarray()[0]
        contributions = text_vec * role_profile
        
        # Get top contributing features
        top_indices = np.argsort(contributions)[-top_n:][::-1]
        top_skills = [(feature_names[idx], contributions[idx]) for idx in top_indices if contributions[idx] > 0]
        
        return top_skills

def train_model(data_path: str = 'data/indian_synthetic_dataset.csv',
               artifacts_dir: str = 'artifacts',
               test_size: float = 0.2):
    """Main training function."""
    print("=" * 60)
    print("Career Recommendation System - Model Training")
    print("=" * 60)
    
    # Preprocess dataset
    print("\nPreprocessing dataset...")
    df = preprocess_dataset(data_path, save_clean=True)
    print(f"Dataset shape: {df.shape}")
    
    # Create features (this also creates TF-IDF vectorizer)
    print("\nCreating features...")
    X, y, tfidf_vectorizer, scaler, label_encoder, roles = create_features(df)
    print(f"Feature matrix shape: {X.shape}")
    print(f"Number of classes: {len(roles)}")
    
    # Create role profiles for content-based filtering
    print("\nCreating role profiles...")
    role_profiles_matrix, roles_list = create_role_profiles(df, tfidf_vectorizer)
    print(f"Role profiles matrix shape: {role_profiles_matrix.shape}")
    
    # Split data
    print("\nSplitting data into train/test sets...")
    # For sparse matrices, we need to split indices and then index
    indices = np.arange(len(df))
    train_indices, test_indices = train_test_split(
        indices, test_size=test_size, random_state=42, stratify=y
    )
    
    X_train = X[train_indices]
    X_test = X[test_indices]
    y_train = y[train_indices]
    y_test = y[test_indices]
    df_train = df.iloc[train_indices].reset_index(drop=True)
    df_test = df.iloc[test_indices].reset_index(drop=True)
    
    print(f"Train set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # Train model
    print("\n" + "=" * 60)
    model = HybridCareerRecommender(use_content_based=True, content_weight=0.3)
    
    # Get text profiles for training (for content-based component)
    text_profiles_train = df_train['text_profile'].fillna('').astype(str).tolist()
    
    model.fit(X_train, y_train, tfidf_vectorizer, scaler, label_encoder, 
              role_profiles_matrix, roles_list)
    
    # Evaluate on test set
    print("\n" + "=" * 60)
    print("Evaluating on test set...")
    text_profiles_test = df_test['text_profile'].fillna('').astype(str).tolist()
    y_pred = model.predict(X_test, text_profiles_test, top_k=1)
    
    # Convert y_test back to role names for reporting
    y_test_names = label_encoder.inverse_transform(y_test)
    
    accuracy = accuracy_score(y_test_names, y_pred)
    print(f"\nTest Accuracy: {accuracy:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test_names, y_pred))
    
    # Save artifacts
    print("\n" + "=" * 60)
    print("Saving artifacts...")
    os.makedirs(artifacts_dir, exist_ok=True)
    
    # Save model
    with open(os.path.join(artifacts_dir, 'model.pkl'), 'wb') as f:
        pickle.dump(model, f)
    print(f"[OK] Model saved to {artifacts_dir}/model.pkl")
    
    # Save TF-IDF vectorizer
    with open(os.path.join(artifacts_dir, 'tfidf_vectorizer.pkl'), 'wb') as f:
        pickle.dump(tfidf_vectorizer, f)
    print(f"[OK] TF-IDF vectorizer saved to {artifacts_dir}/tfidf_vectorizer.pkl")
    
    # Save scaler
    with open(os.path.join(artifacts_dir, 'scaler.pkl'), 'wb') as f:
        pickle.dump(scaler, f)
    print(f"[OK] Scaler saved to {artifacts_dir}/scaler.pkl")
    
    # Save label encoder
    with open(os.path.join(artifacts_dir, 'label_encoder.pkl'), 'wb') as f:
        pickle.dump(label_encoder, f)
    print(f"[OK] Label encoder saved to {artifacts_dir}/label_encoder.pkl")
    
    # Save role profiles (as dict for backward compatibility in app)
    role_profiles_dict = {role: role_profiles_matrix[i] for i, role in enumerate(roles_list)}
    with open(os.path.join(artifacts_dir, 'role_profiles.pkl'), 'wb') as f:
        pickle.dump(role_profiles_dict, f)
    print(f"[OK] Role profiles saved to {artifacts_dir}/role_profiles.pkl")
    
    # Also save roles list
    with open(os.path.join(artifacts_dir, 'roles_list.pkl'), 'wb') as f:
        pickle.dump(roles_list, f)
    print(f"[OK] Roles list saved to {artifacts_dir}/roles_list.pkl")
    
    print("\n" + "=" * 60)
    print("Training complete! All artifacts saved.")
    print("=" * 60)

if __name__ == '__main__':
    train_model()
