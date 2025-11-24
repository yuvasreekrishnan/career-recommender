# AI Career Recommendation System

A comprehensive end-to-end AI-powered career recommendation system that provides personalized career path suggestions based on skills, experience, education, and background.

## 🎯 Features

- **Indian Job Market Dataset**: Generates 100,000 realistic career profiles tailored for Indian market
- **Resume PDF Upload**: Upload your resume (PDF) to automatically extract skills and get recommendations
- **Hybrid Recommendation Model**: Combines Logistic Regression classifier with content-based filtering
- **Comprehensive Evaluation**: Top-k accuracy, MAP@k, confusion matrices, and class imbalance analysis
- **Interactive Web App**: Streamlit-based interface for getting personalized recommendations
- **Production Ready**: Docker support, unit tests, and integration tests

## 📁 Project Structure

```
careerrecommendationsystem/
├── data/                   # Dataset storage
├── src/                    # Source code
│   ├── generate_indian_data.py  # Indian market data generator
│   ├── resume_parser.py     # PDF resume parser
│   ├── preprocess_resume.py # Resume feature extraction
│   ├── preprocess.py       # Data preprocessing and embeddings
│   ├── train.py            # Model training
│   ├── evaluate.py        # Model evaluation
│   └── app.py             # Streamlit application
├── artifacts/              # Saved models and artifacts
├── notebooks/              # Jupyter notebooks (optional)
├── tests/                  # Unit and integration tests
├── Dockerfile             # Docker configuration
├── requirements.txt       # Python dependencies
└── README.md              # This file
```

## 🚀 Quick Start

### Prerequisites

- Python 3.9+
- pip

### Installation

1. **Clone the repository** (or navigate to the project directory)

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

### Running the Pipeline

#### Step 1: Generate Indian Dataset

Generate the Indian job market dataset (100,000 rows):

```bash
python src/generate_indian_data.py
```

This will create:
- `data/indian_synthetic_dataset.csv` with 100,000 synthetic career profiles
- `data/indian_sample.csv` with 200 sample rows

**Note**: The dataset includes 15% noisy rows with typos, missing commas, and spelling errors to test robustness.

#### Step 2: Preprocess Data

Preprocess the dataset (normalize skills, create embeddings):

```bash
python src/preprocess.py
```

This will create `data/career_dataset_processed.csv` and prepare features.

#### Step 3: Train Model

Train the hybrid recommendation model:

```bash
python src/train.py
```

This will:
- Train the LogisticRegression classifier
- Create role profiles (mean TF-IDF vectors)
- Save all artifacts to `artifacts/` directory:
  - `model.pkl` - Trained model
  - `tfidf_vectorizer.pkl` - TF-IDF vectorizer
  - `scaler.pkl` - Feature scaler
  - `label_encoder.pkl` - Label encoder
  - `role_profiles.pkl` - Role profiles for content-based filtering

#### Step 4: Evaluate Model

Evaluate the model performance:

```bash
python src/evaluate.py
```

This will generate:
- Top-1, Top-3, Top-5 accuracy metrics
- MAP@3 and MAP@5 scores
- Confusion matrix (saved as `artifacts/confusion_matrix.png`)
- Class imbalance report (saved as `artifacts/class_imbalance.png`)
- Classification report

#### Step 5: Run Streamlit App

Launch the interactive web application:

```bash
streamlit run src/app.py
```

The app will open in your browser at `http://localhost:8501`

## 🐳 Docker Usage

### Build Docker Image

```bash
docker build -t career-recommender .
```

### Run Container

```bash
docker run -p 8501:8501 career-recommender
```

### Run with Volume Mounts (for data persistence)

```bash
docker run -p 8501:8501 \
  -v $(pwd)/data:/app/data \
  -v $(pwd)/artifacts:/app/artifacts \
  career-recommender
```

## 🧪 Testing

Run unit tests:

```bash
pytest tests/ -v
```

Run with coverage:

```bash
pytest tests/ --cov=src --cov-report=html
```

## 📊 Dataset Schema

The generated dataset (`career_dataset.csv`) contains the following columns:

- **id**: Unique identifier
- **years_experience**: Years of work experience (0-15)
- **education_level**: High School, Diploma, Certificate, Bachelor, Master, PhD
- **skills**: Comma-separated list of skills (with intentional typos/noise)
- **interests**: Comma-separated list of interests
- **current_role**: Current job role (or "None" for freshers)
- **target_role**: Target/desired job role
- **industry**: Industry sector
- **location**: Geographic location
- **salary**: Estimated salary (based on role, experience, education, location)
- **is_fresher**: Boolean flag indicating if the person is a fresher

## 🎓 Model Architecture

The system uses a **hybrid recommendation approach**:

1. **Logistic Regression Classifier**: 
   - Learns from historical career transitions
   - Uses features: years of experience, education, industry, location, TF-IDF embeddings

2. **Content-Based Filtering**:
   - Creates role profiles as mean TF-IDF vectors for each role
   - Computes cosine similarity between user skills and role profiles
   - Weighted combination with classifier predictions

3. **Final Recommendation**:
   - Combines both approaches with configurable weights
   - Returns top-k recommendations with confidence scores

## 📈 Evaluation Metrics

The system evaluates performance using:

- **Top-1 Accuracy**: Percentage of correct top predictions
- **Top-3 Accuracy**: Percentage of correct predictions in top 3
- **Top-5 Accuracy**: Percentage of correct predictions in top 5
- **MAP@k**: Mean Average Precision at k
- **Confusion Matrix**: Visual representation of classification performance
- **Class Imbalance Report**: Analysis of role distribution

## 🔧 Configuration

### Model Parameters

You can modify model parameters in `src/train.py`:

```python
model = HybridCareerRecommender(
    use_content_based=True,  # Enable content-based filtering
    content_weight=0.3       # Weight for content-based component (0-1)
)
```

### Data Generation

Modify `src/generate_data.py` to:
- Adjust number of rows: `generate_dataset(n_rows=100000)`
- Add new roles to `ROLE_SKILL_MAPPINGS`
- Modify skill aliases and typos

## 📝 Example Usage

### Using the Streamlit App

1. Enter your skills (comma-separated): `python, machine learning, sql, pandas`
2. Set your years of experience: `2`
3. Select education level: `Master`
4. Choose industry and location
5. Click "Get Recommendations"
6. View top-k career recommendations with confidence scores and contributing skills

### Programmatic Usage

```python
import pickle
import pandas as pd
from src.train import HybridCareerRecommender
from src.preprocess import normalize_skills_column, create_features, create_tfidf_embeddings

# Load model
with open('artifacts/model.pkl', 'rb') as f:
    model = pickle.load(f)

# Prepare input
df = pd.DataFrame({
    'skills': ['python, machine learning, sql'],
    'years_experience': [2],
    'education_level': ['Master'],
    'industry': ['Technology'],
    'location': ['San Francisco'],
    'is_fresher': [False],
    'salary': [0]
})

# Get recommendations
df = normalize_skills_column(df, 'skills')
tfidf_embeddings, _ = create_tfidf_embeddings(df, 'skills')
features = create_features(df, tfidf_embeddings)
predictions = model.predict(features, df['skills'].tolist(), top_k=5)
print(predictions)
```

## 🛠️ Troubleshooting

### Issue: Artifacts not found

**Solution**: Make sure you've run the training script first:
```bash
python src/train.py
```

### Issue: Memory errors during data generation

**Solution**: Generate data in smaller batches or reduce `n_rows` in `generate_data.py`

### Issue: Sentence transformers not loading

**Solution**: The system works without sentence-transformers. Set `use_sentence_transformers=False` in preprocessing.

## 📄 License

This project is provided as-is for educational and demonstration purposes.

## 🤝 Contributing

Feel free to submit issues, fork the repository, and create pull requests for any improvements.

## 📧 Contact

For questions or issues, please open an issue on the repository.

---

**Note**: This system uses synthetic data for demonstration purposes. For production use, replace with real career transition data.

