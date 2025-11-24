"""
Indian job market dataset generator for career recommendation system.
Generates 100,000 rows with Indian-specific roles, locations, education levels, and industries.
Includes 15% noisy rows with typos, missing commas, swapped characters, wrong spellings, truncated tokens.
"""

import pandas as pd
import numpy as np
import random
from typing import List, Dict

# Set random seeds for reproducibility
np.random.seed(42)
random.seed(42)

# Indian Education Levels
EDUCATION_LEVELS = [
    'B.E.', 'B.Tech', 'M.Tech', 'MBA', 'Diploma', 'B.Sc', 'M.Sc', 
    'B.Com', 'M.Com', 'BBA', 'MCA', 'BCA', 'Ph.D', 'Certificate', 
    '12th Pass', '10th Pass'
]

# Indian Job Roles
INDIAN_ROLES = [
    'Software Engineer', 'Data Analyst', 'Product Manager', 'DevOps Engineer',
    'Data Scientist', 'Business Analyst', 'QA Engineer', 'Frontend Developer',
    'Backend Developer', 'Full Stack Developer', 'Machine Learning Engineer',
    'Cloud Architect', 'Cybersecurity Analyst', 'UX Designer', 'Marketing Manager',
    'Sales Manager', 'HR Manager', 'Finance Manager', 'Operations Manager',
    'Project Manager', 'Technical Lead', 'Solution Architect', 'Database Administrator',
    'Network Engineer', 'System Administrator', 'Mobile App Developer', 'UI Developer',
    'Digital Marketing Manager', 'Content Writer', 'Business Development Manager'
]

# Indian Industries
INDIAN_INDUSTRIES = [
    'IT Services', 'Banking', 'EdTech', 'Agriculture Tech', 'Healthcare',
    'E-commerce', 'FinTech', 'Manufacturing', 'Consulting', 'Media & Entertainment',
    'Telecommunications', 'Real Estate', 'Retail', 'Automotive', 'Pharmaceuticals',
    'Energy', 'Logistics', 'Travel & Tourism', 'Food & Beverages', 'Textiles'
]

# Indian Cities
INDIAN_CITIES = [
    'Bengaluru', 'Hyderabad', 'Chennai', 'Delhi', 'Pune', 'Mumbai',
    'Kolkata', 'Ahmedabad', 'Gurgaon', 'Noida', 'Jaipur', 'Indore',
    'Coimbatore', 'Kochi', 'Chandigarh', 'Vadodara', 'Nagpur', 'Lucknow',
    'Visakhapatnam', 'Thane', 'Remote'
]

# Role-Skill Mappings (Indian context)
ROLE_SKILL_MAPPINGS = {
    'Software Engineer': ['java', 'python', 'javascript', 'sql', 'git', 'spring boot', 'hibernate', 'rest api', 'microservices', 'agile'],
    'Data Analyst': ['sql', 'excel', 'python', 'tableau', 'power bi', 'statistics', 'pandas', 'data visualization', 'sql server', 'mysql'],
    'Data Scientist': ['python', 'r', 'sql', 'machine learning', 'statistics', 'pandas', 'numpy', 'tensorflow', 'pytorch', 'jupyter', 'scikit-learn'],
    'DevOps Engineer': ['docker', 'kubernetes', 'aws', 'jenkins', 'git', 'python', 'bash', 'terraform', 'ci/cd', 'linux', 'ansible'],
    'Product Manager': ['agile', 'scrum', 'product strategy', 'stakeholder management', 'analytics', 'user research', 'roadmap', 'jira'],
    'UX Designer': ['figma', 'adobe xd', 'user research', 'wireframing', 'prototyping', 'design thinking', 'usability testing', 'sketch'],
    'Marketing Manager': ['digital marketing', 'seo', 'google analytics', 'content marketing', 'social media', 'campaign management', 'sem'],
    'Business Analyst': ['sql', 'excel', 'requirements analysis', 'process modeling', 'stakeholder management', 'data analysis', 'uml'],
    'Machine Learning Engineer': ['python', 'machine learning', 'deep learning', 'tensorflow', 'pytorch', 'mlops', 'aws', 'docker', 'kubernetes'],
    'Frontend Developer': ['javascript', 'react', 'html', 'css', 'typescript', 'vue', 'angular', 'webpack', 'npm', 'redux'],
    'Backend Developer': ['python', 'java', 'node.js', 'sql', 'rest api', 'graphql', 'microservices', 'docker', 'aws', 'spring boot'],
    'Full Stack Developer': ['javascript', 'python', 'react', 'node.js', 'sql', 'html', 'css', 'rest api', 'aws', 'docker', 'mongodb'],
    'Cloud Architect': ['aws', 'azure', 'gcp', 'docker', 'kubernetes', 'terraform', 'cloud security', 'microservices', 'devops'],
    'Cybersecurity Analyst': ['network security', 'penetration testing', 'siem', 'firewall', 'vulnerability assessment', 'linux', 'python', 'ethical hacking'],
    'QA Engineer': ['testing', 'selenium', 'python', 'jira', 'test automation', 'api testing', 'agile', 'bug tracking', 'postman'],
    'Sales Manager': ['sales', 'customer relationship', 'negotiation', 'communication', 'crm', 'lead generation', 'business development'],
    'HR Manager': ['recruitment', 'talent management', 'hr policies', 'employee relations', 'performance management', 'compensation'],
    'Finance Manager': ['financial analysis', 'accounting', 'budgeting', 'financial planning', 'sap', 'tally', 'excel', 'auditing'],
    'Operations Manager': ['operations management', 'process improvement', 'supply chain', 'logistics', 'quality control', 'six sigma'],
    'Project Manager': ['project management', 'agile', 'scrum', 'pmp', 'stakeholder management', 'risk management', 'jira', 'ms project'],
    'Technical Lead': ['java', 'python', 'architecture', 'code review', 'mentoring', 'agile', 'system design', 'microservices'],
    'Solution Architect': ['architecture', 'aws', 'azure', 'system design', 'microservices', 'cloud', 'enterprise architecture'],
    'Database Administrator': ['sql', 'mysql', 'postgresql', 'oracle', 'database optimization', 'backup', 'recovery', 'performance tuning'],
    'Network Engineer': ['networking', 'ccna', 'routing', 'switching', 'firewall', 'tcp/ip', 'vpn', 'network security'],
    'System Administrator': ['linux', 'windows server', 'active directory', 'backup', 'monitoring', 'shell scripting', 'troubleshooting'],
    'Mobile App Developer': ['android', 'ios', 'react native', 'flutter', 'kotlin', 'swift', 'mobile development', 'api integration'],
    'UI Developer': ['html', 'css', 'javascript', 'react', 'angular', 'responsive design', 'ui/ux', 'bootstrap'],
    'Digital Marketing Manager': ['seo', 'sem', 'social media marketing', 'google ads', 'facebook ads', 'content marketing', 'analytics'],
    'Content Writer': ['content writing', 'seo writing', 'copywriting', 'blogging', 'content strategy', 'social media', 'grammar'],
    'Business Development Manager': ['business development', 'sales', 'client acquisition', 'market research', 'negotiation', 'relationship building']
}

# Interests
INTERESTS = [
    'problem solving', 'innovation', 'team collaboration', 'leadership', 'creativity',
    'data analysis', 'user experience', 'technology trends', 'business strategy',
    'machine learning', 'web development', 'mobile apps', 'cloud computing',
    'cybersecurity', 'product design', 'marketing analytics', 'project management',
    'startup ecosystem', 'open source', 'mentoring', 'research'
]

# Typo generation functions
def add_typos(text: str, typo_prob: float = 0.15) -> str:
    """Add random typos to text with various error types."""
    if random.random() > typo_prob:
        return text
    
    chars = list(text)
    if len(chars) <= 2:
        return text
    
    error_type = random.random()
    
    if error_type < 0.3:  # Character substitution
        idx = random.randint(0, len(chars) - 1)
        chars[idx] = random.choice('abcdefghijklmnopqrstuvwxyz')
    elif error_type < 0.5:  # Character deletion
        idx = random.randint(0, len(chars) - 1)
        chars.pop(idx)
    elif error_type < 0.7:  # Character insertion
        idx = random.randint(0, len(chars))
        chars.insert(idx, random.choice('abcdefghijklmnopqrstuvwxyz'))
    elif error_type < 0.85:  # Character swap
        if len(chars) >= 2:
            idx1 = random.randint(0, len(chars) - 2)
            idx2 = idx1 + 1
            chars[idx1], chars[idx2] = chars[idx2], chars[idx1]
    else:  # Truncation (remove last character)
        if len(chars) > 1:
            chars.pop()
    
    return ''.join(chars)

def add_missing_comma(text: str, prob: float = 0.1) -> str:
    """Remove some commas to create missing comma errors."""
    if random.random() > prob:
        return text
    return text.replace(', ', ' ', 1) if ', ' in text else text

def add_wrong_spelling(text: str, prob: float = 0.1) -> str:
    """Add common spelling mistakes."""
    if random.random() > prob:
        return text
    
    common_mistakes = {
        'python': 'pythn', 'pythn': 'python',
        'javascript': 'javascrip', 'javascrip': 'javascript',
        'machine learning': 'machine lerning', 'machine lerning': 'machine learning',
        'react': 'reac', 'reac': 'react',
        'docker': 'dockr', 'dockr': 'docker',
        'kubernetes': 'kubernete', 'kubernete': 'kubernetes',
        'database': 'databse', 'databse': 'database',
        'management': 'managment', 'managment': 'management'
    }
    
    for wrong, correct in common_mistakes.items():
        if wrong in text.lower():
            return text.replace(wrong, correct)
    
    return text

def introduce_noise(text: str, noise_level: float = 0.15) -> str:
    """Apply various noise transformations to text."""
    if random.random() > noise_level:
        return text
    
    # Apply different noise types
    text = add_typos(text, typo_prob=0.3)
    text = add_missing_comma(text, prob=0.2)
    text = add_wrong_spelling(text, prob=0.2)
    
    return text

def generate_skills_for_role(role: str, num_skills: int = None, add_noise: bool = False) -> List[str]:
    """Generate skills for a given role with optional noise."""
    base_skills = ROLE_SKILL_MAPPINGS.get(role, ['communication', 'problem solving', 'teamwork'])
    
    # Add some random skills
    all_skills = list(set([s for skills in ROLE_SKILL_MAPPINGS.values() for s in skills]))
    additional_skills = random.sample(all_skills, min(3, len(all_skills)))
    
    combined_skills = base_skills + additional_skills
    num_skills = num_skills or random.randint(5, 12)
    selected_skills = random.sample(combined_skills, min(num_skills, len(combined_skills)))
    
    # Add noise if requested
    if add_noise:
        selected_skills = [introduce_noise(skill, noise_level=0.2) for skill in selected_skills]
    
    return selected_skills

def generate_interests_for_role(role: str) -> List[str]:
    """Generate interests based on role."""
    role_interests = {
        'Software Engineer': ['problem solving', 'technology trends', 'innovation'],
        'Data Scientist': ['data analysis', 'machine learning', 'problem solving'],
        'Data Analyst': ['data analysis', 'problem solving', 'business strategy'],
        'UX Designer': ['user experience', 'creativity', 'design thinking'],
        'Product Manager': ['business strategy', 'innovation', 'leadership'],
        'Marketing Manager': ['marketing analytics', 'creativity', 'business strategy'],
    }
    
    base_interests = role_interests.get(role, ['problem solving', 'innovation'])
    additional = random.sample(INTERESTS, random.randint(2, 5))
    return list(set(base_interests + additional))

def generate_salary(role: str, years_experience: int, education_level: str, location: str) -> float:
    """Generate realistic Indian salary in INR based on role, experience, education, and location."""
    # Base salaries in INR (annual)
    base_salaries = {
        'Software Engineer': 600000,
        'Data Scientist': 900000,
        'Data Analyst': 500000,
        'DevOps Engineer': 800000,
        'Product Manager': 1200000,
        'UX Designer': 650000,
        'Marketing Manager': 700000,
        'Business Analyst': 550000,
        'Machine Learning Engineer': 1000000,
        'Frontend Developer': 600000,
        'Backend Developer': 700000,
        'Full Stack Developer': 750000,
        'Cloud Architect': 1500000,
        'Cybersecurity Analyst': 800000,
        'QA Engineer': 500000,
        'Sales Manager': 800000,
        'HR Manager': 700000,
        'Finance Manager': 900000,
        'Operations Manager': 850000,
        'Project Manager': 1000000,
        'Technical Lead': 1200000,
        'Solution Architect': 1400000,
        'Database Administrator': 700000,
        'Network Engineer': 600000,
        'System Administrator': 550000,
        'Mobile App Developer': 650000,
        'UI Developer': 550000,
        'Digital Marketing Manager': 700000,
        'Content Writer': 400000,
        'Business Development Manager': 750000
    }
    
    base = base_salaries.get(role, 600000)
    
    # Experience multiplier (Indian market)
    exp_multiplier = 1 + (years_experience * 0.12)
    
    # Education multiplier
    edu_multipliers = {
        '10th Pass': 0.6,
        '12th Pass': 0.7,
        'Diploma': 0.85,
        'Certificate': 0.9,
        'B.E.': 1.0,
        'B.Tech': 1.0,
        'B.Sc': 0.95,
        'B.Com': 0.95,
        'BBA': 0.95,
        'BCA': 0.95,
        'MCA': 1.1,
        'M.Tech': 1.15,
        'M.Sc': 1.1,
        'M.Com': 1.05,
        'MBA': 1.2,
        'Ph.D': 1.3,
    }
    edu_multiplier = edu_multipliers.get(education_level, 1.0)
    
    # Location multiplier (Indian cities)
    location_multipliers = {
        'Bengaluru': 1.2,
        'Mumbai': 1.3,
        'Delhi': 1.15,
        'Hyderabad': 1.1,
        'Pune': 1.1,
        'Chennai': 1.05,
        'Gurgaon': 1.15,
        'Noida': 1.1,
        'Kolkata': 0.95,
        'Ahmedabad': 0.9,
        'Jaipur': 0.85,
        'Indore': 0.85,
        'Coimbatore': 0.9,
        'Kochi': 0.9,
        'Chandigarh': 0.95,
        'Vadodara': 0.85,
        'Nagpur': 0.85,
        'Lucknow': 0.85,
        'Visakhapatnam': 0.85,
        'Thane': 1.0,
        'Remote': 1.0,
    }
    loc_multiplier = location_multipliers.get(location, 1.0)
    
    salary = base * exp_multiplier * edu_multiplier * loc_multiplier
    # Add some noise (±10%)
    salary *= random.uniform(0.9, 1.1)
    
    return round(salary, 2)

def generate_dataset(n_rows: int = 100000) -> pd.DataFrame:
    """Generate synthetic Indian career recommendation dataset."""
    data = []
    
    roles = INDIAN_ROLES
    
    # Determine how many rows should have noise (15%)
    noisy_rows = int(n_rows * 0.15)
    noisy_indices = set(random.sample(range(n_rows), noisy_rows))
    
    for i in range(n_rows):
        is_noisy = i in noisy_indices
        
        # Current role (can be None for freshers)
        is_fresher = random.random() < 0.2
        current_role = None if is_fresher else random.choice(roles)
        
        # Target role (different from current for career transitions)
        if current_role:
            available_roles = [r for r in roles if r != current_role]
            target_role = random.choice(available_roles)
        else:
            target_role = random.choice(roles)
        
        # Years of experience
        if is_fresher:
            years_experience = 0
        else:
            years_experience = random.randint(1, 15)
        
        # Education level
        education_level = random.choice(EDUCATION_LEVELS)
        
        # Generate skills based on target role (with noise if flagged)
        skills = generate_skills_for_role(target_role, add_noise=is_noisy)
        skills_str = ', '.join(skills)
        
        # Add noise to skills string if needed
        if is_noisy and random.random() < 0.3:
            skills_str = introduce_noise(skills_str, noise_level=0.3)
        
        # Interests
        interests = generate_interests_for_role(target_role)
        interests_str = ', '.join(interests)
        
        # Add noise to interests if needed
        if is_noisy and random.random() < 0.2:
            interests_str = introduce_noise(interests_str, noise_level=0.2)
        
        # Industry
        industry = random.choice(INDIAN_INDUSTRIES)
        
        # Location
        location = random.choice(INDIAN_CITIES)
        
        # Salary (based on target role)
        salary = generate_salary(target_role, years_experience, education_level, location)
        
        # Create normalized versions
        skills_norm = skills_str.lower().replace(',', ' ').strip()
        interests_norm = interests_str.lower().replace(',', ' ').strip()
        text_profile = (skills_norm + " " + interests_norm).strip()
        
        data.append({
            'id': i + 1,
            'years_experience': years_experience,
            'education_level': education_level,
            'skills': skills_str,
            'interests': interests_str,
            'current_role': current_role if current_role else 'None',
            'target_role': target_role,
            'industry': industry,
            'location': location,
            'salary': salary,
            'is_fresher': is_fresher,
            'skills_norm': skills_norm,
            'interests_norm': interests_norm,
            'text_profile': text_profile
        })
    
    df = pd.DataFrame(data)
    return df

if __name__ == '__main__':
    print("Generating Indian synthetic career dataset...")
    print("=" * 60)
    
    df = generate_dataset(n_rows=100000)
    
    # Save full dataset
    output_path = 'data/indian_synthetic_dataset.csv'
    df.to_csv(output_path, index=False)
    print(f"[OK] Full dataset generated successfully! Saved to {output_path}")
    print(f"  Shape: {df.shape}")
    
    # Save 200-row sample
    sample_path = 'data/indian_sample.csv'
    df_sample = df.sample(n=200, random_state=42)
    df_sample.to_csv(sample_path, index=False)
    print(f"[OK] Sample dataset (200 rows) saved to {sample_path}")
    
    print(f"\nDataset Statistics:")
    print(f"  Total rows: {len(df)}")
    print(f"  Total columns: {len(df.columns)}")
    print(f"  Unique roles: {df['target_role'].nunique()}")
    print(f"  Unique cities: {df['location'].nunique()}")
    print(f"  Unique industries: {df['industry'].nunique()}")
    print(f"  Freshers: {df['is_fresher'].sum()} ({df['is_fresher'].mean()*100:.1f}%)")
    
    print(f"\nTarget role distribution (top 10):")
    print(df['target_role'].value_counts().head(10))
    
    print(f"\nLocation distribution (top 10):")
    print(df['location'].value_counts().head(10))
    
    print(f"\nFirst few rows:")
    print(df.head())
    
    print("\n" + "=" * 60)
    print("Dataset generation complete!")
    print("=" * 60)

