# Data Directory

This directory contains the generated Indian career recommendation datasets.

## Files

- `indian_synthetic_dataset.csv`: Full synthetic dataset with 100,000 rows for Indian job market
- `indian_sample.csv`: Sample dataset with 200 rows for quick testing

## Dataset Schema

| Column | Type | Description |
|--------|------|-------------|
| id | int | Unique identifier |
| years_experience | int | Years of work experience (0-15) |
| education_level | str | Indian education level (B.E., B.Tech, M.Tech, MBA, Diploma, etc.) |
| skills | str | Comma-separated list of skills (may contain noise) |
| interests | str | Comma-separated list of interests |
| current_role | str | Current job role (or "None" for freshers) |
| target_role | str | Target/desired job role |
| industry | str | Indian industry sector (IT Services, Banking, EdTech, etc.) |
| location | str | Indian city (Bengaluru, Hyderabad, Chennai, Delhi, etc.) |
| salary | float | Estimated salary in INR |
| is_fresher | bool | Boolean flag for freshers |
| skills_norm | str | Normalized skills (lowercase, space-separated) |
| interests_norm | str | Normalized interests (lowercase, space-separated) |
| text_profile | str | Combined normalized skills and interests for model input |

## Indian Job Market Context

### Education Levels
- **Engineering**: B.E., B.Tech, M.Tech
- **Management**: MBA, BBA
- **Science**: B.Sc, M.Sc
- **Commerce**: B.Com, M.Com
- **Computer Applications**: BCA, MCA
- **Others**: Diploma, Certificate, Ph.D, 12th Pass, 10th Pass

### Job Roles
30+ roles including:
- Software Engineer, Data Analyst, Data Scientist
- Product Manager, DevOps Engineer, Machine Learning Engineer
- Business Analyst, QA Engineer, Cloud Architect
- Sales Manager, HR Manager, Finance Manager
- And more...

### Industries
- IT Services, Banking, EdTech, Agriculture Tech
- Healthcare, E-commerce, FinTech, Manufacturing
- Consulting, Media & Entertainment, Telecommunications
- And more...

### Cities
- Tier 1: Bengaluru, Mumbai, Delhi, Hyderabad, Pune, Chennai
- Tier 2: Kolkata, Ahmedabad, Gurgaon, Noida, Jaipur
- Others: Indore, Coimbatore, Kochi, Chandigarh, and more
- Remote option available

## Noise Rules

The dataset includes **15% noisy rows** with the following types of errors:

1. **Typos**: Random character substitution, deletion, insertion
2. **Missing Commas**: Comma-separated values with missing separators
3. **Swapped Characters**: Adjacent characters swapped
4. **Wrong Spellings**: Common spelling mistakes (e.g., "pythn" for "python", "javascrip" for "javascript")
5. **Truncated Tokens**: Skills/interests with last character removed

### Noise Examples
- `python` → `pythn` (typo)
- `machine learning` → `machine lerning` (wrong spelling)
- `react, angular` → `react angular` (missing comma)
- `docker` → `dockr` (truncated)
- `javascript` → `javascrip` (character deletion)

## Sample Data

Example row:
```
id,years_experience,education_level,skills,interests,current_role,target_role,industry,location,salary,is_fresher,skills_norm,interests_norm,text_profile
1,2,M.Tech,"python, machine learning, sql, pandas, numpy","data analysis, machine learning, problem solving",None,Data Scientist,IT Services,Bengaluru,1150000.0,False,"python machine learning sql pandas numpy","data analysis machine learning problem solving","python machine learning sql pandas numpy data analysis machine learning problem solving"
```

## Salary Ranges

Salaries are in INR (Indian Rupees) and vary based on:
- **Role**: Base salary ranges from ₹4L (Content Writer) to ₹15L+ (Cloud Architect)
- **Experience**: ~12% increase per year of experience
- **Education**: Multipliers range from 0.6 (10th Pass) to 1.3 (Ph.D)
- **Location**: Tier 1 cities (Bengaluru, Mumbai) have 1.2-1.3x multiplier

## Usage

To generate the dataset:
```bash
python src/generate_indian_data.py
```

This will create:
- `data/indian_synthetic_dataset.csv` (100,000 rows)
- `data/indian_sample.csv` (200 rows)
