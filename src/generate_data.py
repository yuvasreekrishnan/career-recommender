"""
Data generator script for creating synthetic career recommendation dataset.
Generates realistic skill-role relationships with noise and typos.
"""

import pandas as pd
import numpy as np
import random
from typing import List, Dict

# Set random seeds for reproducibility
np.random.seed(42)
random.seed(42)

# Define realistic role-skill mappings
ROLE_SKILL_MAPPINGS = {
    'Software Engineer': ['python', 'java', 'javascript', 'sql', 'git', 'docker', 'kubernetes', 'aws', 'rest api', 'agile'],
    'Data Scientist': ['python', 'r', 'sql', 'machine learning', 'statistics', 'pandas', 'numpy', 'tensorflow', 'pytorch', 'jupyter'],
    'Data Analyst': ['sql', 'excel', 'python', 'tableau', 'power bi', 'statistics', 'pandas', 'data visualization'],
    'DevOps Engineer': ['docker', 'kubernetes', 'aws', 'jenkins', 'git', 'python', 'bash', 'terraform', 'ci/cd', 'linux'],
    'Product Manager': ['agile', 'scrum', 'product strategy', 'stakeholder management', 'analytics', 'user research', 'roadmap'],
    'UX Designer': ['figma', 'adobe xd', 'user research', 'wireframing', 'prototyping', 'design thinking', 'usability testing'],
    'Marketing Manager': ['digital marketing', 'seo', 'google analytics', 'content marketing', 'social media', 'campaign management'],
    'Business Analyst': ['sql', 'excel', 'requirements analysis', 'process modeling', 'stakeholder management', 'data analysis'],
    'Machine Learning Engineer': ['python', 'machine learning', 'deep learning', 'tensorflow', 'pytorch', 'mlops', 'aws', 'docker'],
    'Frontend Developer': ['javascript', 'react', 'html', 'css', 'typescript', 'vue', 'angular', 'webpack', 'npm'],
    'Backend Developer': ['python', 'java', 'node.js', 'sql', 'rest api', 'graphql', 'microservices', 'docker', 'aws'],
    'Full Stack Developer': ['javascript', 'python', 'react', 'node.js', 'sql', 'html', 'css', 'rest api', 'aws', 'docker'],
    'Cloud Architect': ['aws', 'azure', 'gcp', 'docker', 'kubernetes', 'terraform', 'cloud security', 'microservices'],
    'Cybersecurity Analyst': ['network security', 'penetration testing', 'siem', 'firewall', 'vulnerability assessment', 'linux', 'python'],
    'QA Engineer': ['testing', 'selenium', 'python', 'jira', 'test automation', 'api testing', 'agile', 'bug tracking'],
}

# Education levels
EDUCATION_LEVELS = ['High School', 'Bachelor', 'Master', 'PhD', 'Diploma', 'Certificate']

# Industries
INDUSTRIES = ['Technology', 'Finance', 'Healthcare', 'E-commerce', 'Education', 'Manufacturing', 'Consulting', 'Media']

# Locations
LOCATIONS = ['New York', 'San Francisco', 'London', 'Bangalore', 'Toronto', 'Sydney', 'Berlin', 'Singapore', 'Remote']

# Interests
INTERESTS = [
    'problem solving', 'innovation', 'team collaboration', 'leadership', 'creativity',
    'data analysis', 'user experience', 'technology trends', 'business strategy',
    'machine learning', 'web development', 'mobile apps', 'cloud computing',
    'cybersecurity', 'product design', 'marketing analytics', 'project management'
]

# Skill aliases and variations (for noise)
SKILL_ALIASES = {
    'python': ['python', 'pyton', 'pythn', 'python3', 'python programming'],
    'java': ['java', 'java programming', 'java development'],
    'javascript': ['javascript', 'js', 'javascript programming', 'javascrip'],
    'sql': ['sql', 'mysql', 'postgresql', 'database', 'databases'],
    'machine learning': ['machine learning', 'ml', 'machine-learning', 'ml algorithms'],
    'docker': ['docker', 'docker containers', 'dockerization'],
    'aws': ['aws', 'amazon web services', 'amazon aws'],
    'react': ['react', 'react.js', 'reactjs', 'react framework'],
    'agile': ['agile', 'agile methodology', 'agile development'],
}

# Typo generator
def add_typos(text: str, typo_prob: float = 0.1) -> str:
    """Add random typos to text."""
    if random.random() > typo_prob:
        return text
    
    chars = list(text)
    if len(chars) > 2:
        # Random character substitution
        if random.random() < 0.5:
            idx = random.randint(0, len(chars) - 1)
            chars[idx] = random.choice('abcdefghijklmnopqrstuvwxyz')
        # Random character deletion
        elif random.random() < 0.7:
            idx = random.randint(0, len(chars) - 1)
            chars.pop(idx)
        # Random character insertion
        else:
            idx = random.randint(0, len(chars))
            chars.insert(idx, random.choice('abcdefghijklmnopqrstuvwxyz'))
    
    return ''.join(chars)

def generate_skills_for_role(role: str, num_skills: int = None) -> List[str]:
    """Generate skills for a given role with some noise."""
    base_skills = ROLE_SKILL_MAPPINGS.get(role, ['communication', 'problem solving', 'teamwork'])
    
    # Add some random skills
    all_skills = list(set([s for skills in ROLE_SKILL_MAPPINGS.values() for s in skills]))
    additional_skills = random.sample(all_skills, min(3, len(all_skills)))
    
    combined_skills = base_skills + additional_skills
    num_skills = num_skills or random.randint(5, 10)
    selected_skills = random.sample(combined_skills, min(num_skills, len(combined_skills)))
    
    # Add typos to some skills
    skills_with_typos = [add_typos(skill, typo_prob=0.15) for skill in selected_skills]
    
    return skills_with_typos

def generate_interests_for_role(role: str) -> List[str]:
    """Generate interests based on role."""
    role_interests = {
        'Software Engineer': ['problem solving', 'technology trends', 'innovation'],
        'Data Scientist': ['data analysis', 'machine learning', 'problem solving'],
        'Data Analyst': ['data analysis', 'problem solving', 'business strategy'],
        'UX Designer': ['user experience', 'creativity', 'design thinking'],
        'Product Manager': ['business strategy', 'innovation', 'leadership'],
    }
    
    base_interests = role_interests.get(role, ['problem solving', 'innovation'])
    additional = random.sample(INTERESTS, random.randint(2, 4))
    return list(set(base_interests + additional))

def generate_salary(role: str, years_experience: int, education_level: str, location: str) -> float:
    """Generate realistic salary based on role, experience, education, and location."""
    base_salaries = {
        'Software Engineer': 80000,
        'Data Scientist': 95000,
        'Data Analyst': 65000,
        'DevOps Engineer': 90000,
        'Product Manager': 100000,
        'UX Designer': 75000,
        'Marketing Manager': 70000,
        'Business Analyst': 70000,
        'Machine Learning Engineer': 110000,
        'Frontend Developer': 75000,
        'Backend Developer': 85000,
        'Full Stack Developer': 90000,
        'Cloud Architect': 120000,
        'Cybersecurity Analyst': 85000,
        'QA Engineer': 65000,
    }
    
    base = base_salaries.get(role, 70000)
    
    # Experience multiplier
    exp_multiplier = 1 + (years_experience * 0.08)
    
    # Education multiplier
    edu_multipliers = {
        'High School': 0.8,
        'Diploma': 0.9,
        'Certificate': 0.95,
        'Bachelor': 1.0,
        'Master': 1.15,
        'PhD': 1.3,
    }
    edu_multiplier = edu_multipliers.get(education_level, 1.0)
    
    # Location multiplier
    location_multipliers = {
        'San Francisco': 1.4,
        'New York': 1.3,
        'London': 1.2,
        'Toronto': 1.1,
        'Sydney': 1.15,
        'Berlin': 1.0,
        'Singapore': 1.1,
        'Bangalore': 0.7,
        'Remote': 1.0,
    }
    loc_multiplier = location_multipliers.get(location, 1.0)
    
    salary = base * exp_multiplier * edu_multiplier * loc_multiplier
    # Add some noise
    salary *= random.uniform(0.9, 1.1)
    
    return round(salary, 2)

def generate_dataset(n_rows: int = 100000) -> pd.DataFrame:
    """Generate synthetic career recommendation dataset."""
    data = []
    
    roles = list(ROLE_SKILL_MAPPINGS.keys())
    
    for i in range(n_rows):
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
        
        # Generate skills based on target role (with some noise)
        skills = generate_skills_for_role(target_role)
        skills_str = ', '.join(skills)
        
        # Interests
        interests = generate_interests_for_role(target_role)
        interests_str = ', '.join(interests)
        
        # Industry
        industry = random.choice(INDUSTRIES)
        
        # Location
        location = random.choice(LOCATIONS)
        
        # Salary (based on target role)
        salary = generate_salary(target_role, years_experience, education_level, location)
        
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
            'is_fresher': is_fresher
        })
    
    df = pd.DataFrame(data)
    return df

if __name__ == '__main__':
    print("Generating synthetic career dataset...")
    df = generate_dataset(n_rows=100000)
    
    output_path = 'data/career_dataset.csv'
    df.to_csv(output_path, index=False)
    print(f"Dataset generated successfully! Saved to {output_path}")
    print(f"Shape: {df.shape}")
    print(f"\nFirst few rows:")
    print(df.head())
    print(f"\nTarget role distribution:")
    print(df['target_role'].value_counts())

