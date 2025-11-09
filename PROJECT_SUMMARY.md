# Career Recommendation System - Project Summary

## Overview
A complete end-to-end AI-powered career recommendation system built in Python. The system generates synthetic data, preprocesses it, trains a hybrid recommendation model, evaluates performance, and provides an interactive web interface.

## Project Structure

```
careerrecommendationsystem/
├── data/                          # Dataset storage
│   └── README.md                  # Data documentation
├── src/                           # Source code
│   ├── __init__.py
│   ├── generate_data.py          # Synthetic data generator (100k rows)
│   ├── preprocess.py             # Data preprocessing & embeddings
│   ├── train.py                  # Model training (hybrid approach)
│   ├── evaluate.py               # Model evaluation metrics
│   └── app.py                    # Streamlit web application
├── artifacts/                     # Saved models & artifacts
│   └── .gitkeep
├── tests/                         # Unit & integration tests
│   ├── __init__.py
│   ├── test_data_generation.py
│   ├── test_preprocessing.py
│   ├── test_model.py
│   └── test_integration.py
├── examples/                      # Example usage scripts
│   └── example_usage.py
├── notebooks/                     # Jupyter notebooks (optional)
├── Dockerfile                     # Docker configuration
├── .dockerignore                  # Docker ignore patterns
├── .gitignore                     # Git ignore patterns
├── pytest.ini                     # Pytest configuration
├── requirements.txt               # Python dependencies
├── run_pipeline.py                # Full pipeline runner
└── README.md                      # Main documentation

```

## Key Components

### 1. Data Generation (`src/generate_data.py`)
- Generates 100,000 synthetic career profiles
- Realistic skill-role relationships
- Includes intentional typos and noise (15% typo probability)
- Features: id, years_experience, education_level, skills, interests, current_role, target_role, industry, location, salary, is_fresher
- Salary calculation based on role, experience, education, and location

### 2. Preprocessing (`src/preprocess.py`)
- Skill normalization and alias mapping
- TF-IDF embeddings (500 features, 1-2 ngrams)
- Optional sentence transformer embeddings
- Role profiles (mean TF-IDF vectors per role)
- Feature engineering (combines numerical, categorical, and embeddings)

### 3. Model Training (`src/train.py`)
- **Hybrid Approach**:
  - Logistic Regression classifier (70% weight)
  - Content-based filtering using role profiles (30% weight)
- Saves artifacts: model, tfidf_vectorizer, scaler, label_encoder, role_profiles
- 80/20 train-test split with stratification

### 4. Evaluation (`src/evaluate.py`)
- Top-1, Top-3, Top-5 accuracy
- MAP@3 and MAP@5 (Mean Average Precision)
- Confusion matrix visualization
- Classification report
- Class imbalance analysis

### 5. Streamlit App (`src/app.py`)
- Interactive web interface
- Input: skills, experience, education, industry, location
- Output: Top-k recommendations with confidence scores
- Shows top contributing skills for each recommendation
- Explanations of the recommendation approach

## Technology Stack

- **Core**: Python 3.9+
- **Data**: pandas, numpy
- **ML**: scikit-learn
- **NLP**: TF-IDF, sentence-transformers (optional)
- **Visualization**: matplotlib, seaborn
- **Web**: Streamlit
- **Testing**: pytest, pytest-cov
- **Containerization**: Docker

## Usage Workflow

1. **Generate Data**: `python src/generate_data.py`
2. **Preprocess**: `python src/preprocess.py`
3. **Train**: `python src/train.py`
4. **Evaluate**: `python src/evaluate.py`
5. **Run App**: `streamlit run src/app.py`

Or use the pipeline runner: `python run_pipeline.py`

## Model Architecture

### Hybrid Recommendation System

1. **Logistic Regression Component**:
   - Input: Features (experience, education, industry, location, TF-IDF embeddings)
   - Output: Probability distribution over roles
   - Weight: 70%

2. **Content-Based Component**:
   - Input: User skills (TF-IDF)
   - Process: Cosine similarity with role profiles
   - Output: Similarity scores
   - Weight: 30%

3. **Final Recommendation**:
   - Weighted combination of both components
   - Returns top-k roles with probabilities

## Evaluation Metrics

- **Top-1 Accuracy**: Percentage of correct top predictions
- **Top-3 Accuracy**: Percentage of correct predictions in top 3
- **Top-5 Accuracy**: Percentage of correct predictions in top 5
- **MAP@k**: Mean Average Precision at k (measures ranking quality)
- **Confusion Matrix**: Visual classification performance
- **Class Distribution**: Imbalance analysis

## Testing

- **Unit Tests**: Data generation, preprocessing, model components
- **Integration Tests**: Full pipeline from data generation to training
- Run: `pytest tests/ -v`
- Coverage: `pytest tests/ --cov=src --cov-report=html`

## Docker Support

- Build: `docker build -t career-recommender .`
- Run: `docker run -p 8501:8501 career-recommender`
- With volumes: `docker run -p 8501:8501 -v $(pwd)/data:/app/data -v $(pwd)/artifacts:/app/artifacts career-recommender`

## Key Features

✅ Synthetic data generation with realistic relationships  
✅ Skill normalization and alias mapping  
✅ Hybrid recommendation model  
✅ Comprehensive evaluation metrics  
✅ Interactive web interface  
✅ Docker containerization  
✅ Unit and integration tests  
✅ Modular, well-documented code  
✅ Random seeds for reproducibility  

## Future Enhancements

- Add more roles and skills
- Implement collaborative filtering
- Add user feedback loop
- Real-time model updates
- A/B testing framework
- API endpoints
- Database integration

## Notes

- Uses synthetic data for demonstration
- For production, replace with real career transition data
- Sentence transformers are optional (system works with TF-IDF only)
- All random operations use seed=42 for reproducibility

