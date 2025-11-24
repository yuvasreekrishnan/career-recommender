"""
Pipeline runner script to execute the full career recommendation system pipeline.
"""

import os
import sys

def run_pipeline():
    """Run the complete pipeline."""
    print("=" * 60)
    print("Career Recommendation System - Full Pipeline")
    print("=" * 60)
    
    # Step 1: Generate Indian dataset
    print("\n[1/5] Generating Indian synthetic dataset...")
    os.system("python src/generate_indian_data.py")
    
    # Step 2: Preprocess
    print("\n[2/5] Preprocessing dataset...")
    os.system("python src/preprocess.py")
    
    # Step 3: Train model
    print("\n[3/5] Training model...")
    os.system("python src/train.py")
    
    # Step 4: Evaluate
    print("\n[4/5] Evaluating model...")
    os.system("python src/evaluate.py")
    
    # Step 5: Instructions
    print("\n[5/5] Pipeline complete!")
    print("\n" + "=" * 60)
    print("Next steps:")
    print("1. Run the Streamlit app: streamlit run src/app.py")
    print("2. Check artifacts/ for saved models and evaluation plots")
    print("=" * 60)

if __name__ == '__main__':
    run_pipeline()

