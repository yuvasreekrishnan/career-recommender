# 🚀 Next Steps - Getting Started

Now that all the code is in place, here's what you need to do to get the system running:

## Step-by-Step Guide

### 1. Install Dependencies

First, make sure you have all required packages installed:

```bash
pip install -r requirements.txt
```

**Note**: If you encounter issues with `spacy`, you may need to download the English model separately:
```bash
python -m spacy download en_core_web_sm
```

### 2. Generate the Indian Dataset

Generate the 100,000-row Indian job market dataset:

```bash
python src/generate_indian_data.py
```

**Expected output:**
- ✅ `data/indian_synthetic_dataset.csv` (100,000 rows)
- ✅ `data/indian_sample.csv` (200 rows sample)

**Time**: ~2-5 minutes depending on your system

### 3. Train the Model

Train the hybrid recommendation model on the Indian dataset:

```bash
python src/train.py
```

**Expected output:**
- ✅ Model artifacts saved to `artifacts/`:
  - `model.pkl` - Trained hybrid model
  - `tfidf_vectorizer.pkl` - TF-IDF vectorizer
  - `scaler.pkl` - Feature scaler
  - `label_encoder.pkl` - Label encoder
  - `role_profiles.pkl` - Role profiles
  - `roles_list.pkl` - List of roles

**Time**: ~5-10 minutes depending on your system

### 4. (Optional) Evaluate the Model

Check model performance:

```bash
python src/evaluate.py
```

This will generate:
- Top-1, Top-3, Top-5 accuracy metrics
- MAP@3 and MAP@5 scores
- Confusion matrix plot
- Class imbalance report

### 5. Run the Streamlit App

Launch the interactive web application:

```bash
streamlit run src/app.py
```

The app will open in your browser at `http://localhost:8501`

**Features in the app:**
- 📄 **Upload Resume (PDF)**: Upload your resume to automatically extract skills and experience
- ✍️ **Manual Input**: Enter skills, interests, and experience manually
- 🔎 **Get Recommendations**: View top-5 career role recommendations with confidence scores

### 6. (Optional) Run Tests

Verify everything works correctly:

```bash
pytest tests/ -v
```

Or run specific test suites:
```bash
pytest tests/test_indian_dataset.py -v
pytest tests/test_resume_parser.py -v
pytest tests/test_resume_end_to_end.py -v
```

## Quick Start (All-in-One)

If you want to run everything at once, use the pipeline script:

```bash
python run_pipeline.py
```

This will:
1. Generate the dataset
2. Train the model
3. Evaluate the model
4. Show instructions for running the app

## Testing Resume Upload

To test the resume upload feature:

1. Prepare a sample PDF resume (or use any PDF file for testing)
2. Run the Streamlit app: `streamlit run src/app.py`
3. Click "Upload Resume (PDF)" and select your PDF
4. Review the parsed information (skills, experience, education, location)
5. Click "Use Resume Data for Recommendations" or "Get Recommendations from Resume"

## Troubleshooting

### Issue: ModuleNotFoundError for pdfplumber
```bash
pip install pdfplumber
```

### Issue: ModuleNotFoundError for python-Levenshtein
```bash
pip install python-Levenshtein
```

### Issue: spaCy model not found
```bash
python -m spacy download en_core_web_sm
```

### Issue: Dataset not found when training
Make sure you've run step 2 first:
```bash
python src/generate_indian_data.py
```

### Issue: Artifacts not found when running app
Make sure you've run step 3 first:
```bash
python src/train.py
```

## What's Different from Before?

✅ **Indian Job Market**: All data now uses Indian cities, education levels, industries, and salary ranges (INR)

✅ **Resume Upload**: New feature to upload PDF resumes and automatically extract information

✅ **Better Normalization**: Enhanced skill normalization to handle common typos and variations

✅ **Updated Tests**: New test suites for Indian dataset and resume parsing

## Next Enhancements (Optional)

If you want to extend the system further:

1. **Add more roles**: Edit `INDIAN_ROLES` in `src/generate_indian_data.py`
2. **Improve resume parsing**: Enhance `src/resume_parser.py` with better NLP
3. **Add more cities/industries**: Update lists in `src/generate_indian_data.py`
4. **Customize salary ranges**: Modify `generate_salary()` function
5. **Add more noise types**: Extend noise generation in `generate_indian_data.py`

---

**Ready to start?** Run step 1 and 2 above to generate data and train the model! 🎉


