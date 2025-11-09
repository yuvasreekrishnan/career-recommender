"""
Unit tests for data generation.
"""

import pytest
import pandas as pd
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from generate_data import generate_dataset, generate_skills_for_role

def test_dataset_generation():
    """Test that dataset is generated with correct structure."""
    df = generate_dataset(n_rows=100)
    
    assert len(df) == 100
    assert 'id' in df.columns
    assert 'years_experience' in df.columns
    assert 'education_level' in df.columns
    assert 'skills' in df.columns
    assert 'interests' in df.columns
    assert 'current_role' in df.columns
    assert 'target_role' in df.columns
    assert 'industry' in df.columns
    assert 'location' in df.columns
    assert 'salary' in df.columns
    assert 'is_fresher' in df.columns

def test_dataset_no_duplicates():
    """Test that IDs are unique."""
    df = generate_dataset(n_rows=100)
    assert df['id'].nunique() == 100

def test_fresher_flag():
    """Test that fresher flag is consistent with experience."""
    df = generate_dataset(n_rows=100)
    freshers = df[df['is_fresher'] == True]
    assert all(freshers['years_experience'] == 0)

def test_skill_generation():
    """Test skill generation for roles."""
    skills = generate_skills_for_role('Software Engineer')
    assert len(skills) > 0
    assert isinstance(skills, list)

def test_skill_generation_consistency():
    """Test that skill generation is consistent."""
    skills1 = generate_skills_for_role('Software Engineer')
    skills2 = generate_skills_for_role('Data Scientist')
    assert len(skills1) > 0
    assert len(skills2) > 0
    assert isinstance(skills1, list)
    assert isinstance(skills2, list)

if __name__ == '__main__':
    pytest.main([__file__, '-v'])

