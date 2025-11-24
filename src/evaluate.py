"""
Evaluation scripts for career recommendation system.
Includes top-k metrics, MAP@k, confusion matrix, and class imbalance analysis.
"""

import pandas as pd
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report
)
from scipy import sparse
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from train import HybridCareerRecommender
from preprocess import preprocess_dataset, create_features

def mean_average_precision_at_k(y_true: np.ndarray, y_pred_proba: np.ndarray, 
                                label_encoder, k: int = 5) -> float:
    """Calculate Mean Average Precision at k."""
    n_samples = len(y_true)
    map_scores = []
    
    # Get true label indices
    true_indices = label_encoder.transform(y_true)
    
    for i in range(n_samples):
        # Get top-k predicted indices
        top_k_indices = np.argsort(y_pred_proba[i])[-k:][::-1]
        
        # Check if true label is in top-k
        if true_indices[i] in top_k_indices:
            # Find position of true label
            position = np.where(top_k_indices == true_indices[i])[0][0]
            # Precision at position (1-indexed)
            precision = 1.0 / (position + 1)
            map_scores.append(precision)
        else:
            map_scores.append(0.0)
    
    return np.mean(map_scores)

def top_k_accuracy(y_true: np.ndarray, y_pred_proba: np.ndarray, 
                  label_encoder, k: int) -> float:
    """Calculate top-k accuracy."""
    true_indices = label_encoder.transform(y_true)
    top_k_indices = np.argsort(y_pred_proba, axis=1)[:, -k:]
    
    correct = 0
    for i, true_idx in enumerate(true_indices):
        if true_idx in top_k_indices[i]:
            correct += 1
    
    return correct / len(y_true)

def evaluate_model(artifacts_dir: str = 'artifacts',
                  data_path: str = 'data/indian_synthetic_dataset.csv',
                  test_size: float = 0.2):
    """Comprehensive model evaluation."""
    print("=" * 60)
    print("Career Recommendation System - Model Evaluation")
    print("=" * 60)
    
    # Load artifacts
    print("\nLoading artifacts...")
    with open(os.path.join(artifacts_dir, 'model.pkl'), 'rb') as f:
        model = pickle.load(f)
    
    with open(os.path.join(artifacts_dir, 'tfidf_vectorizer.pkl'), 'rb') as f:
        tfidf_vectorizer = pickle.load(f)
    
    with open(os.path.join(artifacts_dir, 'label_encoder.pkl'), 'rb') as f:
        label_encoder = pickle.load(f)
    
    with open(os.path.join(artifacts_dir, 'scaler.pkl'), 'rb') as f:
        scaler = pickle.load(f)
    
    # Load and preprocess test data
    print("Loading and preprocessing test data...")
    df = preprocess_dataset(data_path, save_clean=False)
    
    # Create features using saved vectorizer and scaler
    X, y, _, _, _, _ = create_features(df, tfidf_vectorizer=tfidf_vectorizer, scaler=scaler)
    
    # Split data (same as training)
    from sklearn.model_selection import train_test_split
    indices = np.arange(len(df))
    _, test_indices = train_test_split(
        indices, test_size=test_size, random_state=42, stratify=y
    )
    
    X_test = X[test_indices]
    y_test = y[test_indices]
    df_test = df.iloc[test_indices].reset_index(drop=True)
    
    print(f"Test set size: {len(df_test)}")
    
    # Get text profiles for content-based component
    text_profiles_test = df_test['text_profile'].fillna('').astype(str).tolist()
    
    # Get predictions
    print("\nGenerating predictions...")
    y_pred_proba = model.predict_proba(X_test, text_profiles_test)
    y_pred = model.predict(X_test, text_profiles_test, top_k=1)
    
    # Convert to role names
    y_test_names = label_encoder.inverse_transform(y_test)
    
    # Top-1 Accuracy
    print("\n" + "=" * 60)
    print("TOP-1 METRICS")
    print("=" * 60)
    top1_accuracy = accuracy_score(y_test_names, y_pred)
    print(f"Top-1 Accuracy: {top1_accuracy:.4f}")
    
    # Top-3 Accuracy
    print("\n" + "=" * 60)
    print("TOP-3 METRICS")
    print("=" * 60)
    top3_accuracy = top_k_accuracy(y_test_names, y_pred_proba, label_encoder, k=3)
    print(f"Top-3 Accuracy: {top3_accuracy:.4f}")
    
    # Top-5 Accuracy
    print("\n" + "=" * 60)
    print("TOP-5 METRICS")
    print("=" * 60)
    top5_accuracy = top_k_accuracy(y_test_names, y_pred_proba, label_encoder, k=5)
    print(f"Top-5 Accuracy: {top5_accuracy:.4f}")
    
    # MAP@k
    print("\n" + "=" * 60)
    print("MEAN AVERAGE PRECISION (MAP@k)")
    print("=" * 60)
    map_at_3 = mean_average_precision_at_k(y_test_names, y_pred_proba, label_encoder, k=3)
    map_at_5 = mean_average_precision_at_k(y_test_names, y_pred_proba, label_encoder, k=5)
    print(f"MAP@3: {map_at_3:.4f}")
    print(f"MAP@5: {map_at_5:.4f}")
    
    # Confusion Matrix
    print("\n" + "=" * 60)
    print("CONFUSION MATRIX")
    print("=" * 60)
    cm = confusion_matrix(y_test_names, y_pred, labels=label_encoder.classes_)
    
    # Save confusion matrix plot
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=label_encoder.classes_,
                yticklabels=label_encoder.classes_)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(artifacts_dir, 'confusion_matrix.png'), dpi=300)
    print(f"Confusion matrix saved to {artifacts_dir}/confusion_matrix.png")
    plt.close()
    
    # Classification Report
    print("\n" + "=" * 60)
    print("CLASSIFICATION REPORT")
    print("=" * 60)
    print(classification_report(y_test_names, y_pred, target_names=label_encoder.classes_))
    
    # Class Imbalance Report
    print("\n" + "=" * 60)
    print("CLASS IMBALANCE REPORT")
    print("=" * 60)
    class_counts = pd.Series(y_test_names).value_counts().sort_index()
    total = len(y_test_names)
    
    print(f"{'Role':<30} {'Count':<10} {'Percentage':<10}")
    print("-" * 50)
    for role, count in class_counts.items():
        percentage = (count / total) * 100
        print(f"{role:<30} {count:<10} {percentage:.2f}%")
    
    # Save class imbalance plot
    plt.figure(figsize=(12, 6))
    class_counts.plot(kind='bar')
    plt.title('Class Distribution in Test Set')
    plt.xlabel('Role')
    plt.ylabel('Count')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(artifacts_dir, 'class_imbalance.png'), dpi=300)
    print(f"\nClass imbalance plot saved to {artifacts_dir}/class_imbalance.png")
    plt.close()
    
    # Summary
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"Top-1 Accuracy: {top1_accuracy:.4f}")
    print(f"Top-3 Accuracy: {top3_accuracy:.4f}")
    print(f"Top-5 Accuracy: {top5_accuracy:.4f}")
    print(f"MAP@3: {map_at_3:.4f}")
    print(f"MAP@5: {map_at_5:.4f}")
    print("=" * 60)

if __name__ == '__main__':
    evaluate_model()
