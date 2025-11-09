# Data Directory

This directory contains the generated career recommendation datasets.

## Files

- `career_dataset.csv`: Original synthetic dataset with 100,000 rows
- `career_dataset_processed.csv`: Preprocessed dataset with normalized skills

## Dataset Schema

| Column | Type | Description |
|--------|------|-------------|
| id | int | Unique identifier |
| years_experience | int | Years of work experience (0-15) |
| education_level | str | Education level (High School, Bachelor, Master, etc.) |
| skills | str | Comma-separated list of skills |
| interests | str | Comma-separated list of interests |
| current_role | str | Current job role (or "None" for freshers) |
| target_role | str | Target/desired job role |
| industry | str | Industry sector |
| location | str | Geographic location |
| salary | float | Estimated salary |
| is_fresher | bool | Boolean flag for freshers |

## Sample Data

Example row:
```
id,years_experience,education_level,skills,interests,current_role,target_role,industry,location,salary,is_fresher
1,2,Master,"python, machine learning, sql, pandas, numpy","data analysis, machine learning, problem solving",None,Data Scientist,Technology,San Francisco,115000.0,False
```

