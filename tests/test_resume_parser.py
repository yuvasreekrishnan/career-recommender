"""
Tests for resume parser functionality.
"""

import pytest
import os
import sys
import tempfile
from unittest.mock import patch, MagicMock

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from resume_parser import (
    extract_skills, extract_years_experience, extract_education,
    extract_location, fix_typos, fuzzy_match_skill, parse_resume
)

def test_fix_typos():
    """Test typo correction."""
    assert fix_typos("pythn programming") == "python programming"
    assert fix_typos("javascrip developer") == "javascript developer"
    assert fix_typos("machine lerning") == "machine learning"
    assert fix_typos("dockr containers") == "docker containers"

def test_fuzzy_match_skill():
    """Test fuzzy skill matching."""
    # Exact match
    assert fuzzy_match_skill("I know python", "python") == True
    
    # Close match
    assert fuzzy_match_skill("I use pythn", "python", threshold=0.7) == True
    
    # No match
    assert fuzzy_match_skill("I know java", "python") == False

def test_extract_skills():
    """Test skill extraction from text."""
    text = """
    Skills: Python, Java, JavaScript, SQL, React, Docker, AWS
    Technologies: Machine Learning, TensorFlow, Kubernetes
    """
    
    skills = extract_skills(text)
    
    # Should find multiple skills
    assert len(skills) > 0, "Should extract at least some skills"
    
    # Check for common skills
    skill_names = [s.lower() for s in skills]
    assert 'python' in skill_names or 'java' in skill_names, \
        "Should extract at least one common skill"

def test_extract_years_experience():
    """Test experience extraction."""
    # Pattern 1: "X years of experience"
    text1 = "I have 5 years of experience in software development"
    assert extract_years_experience(text1) == 5
    
    # Pattern 2: "Experience: X years"
    text2 = "Experience: 3 years in data science"
    assert extract_years_experience(text2) == 3
    
    # Pattern 3: "X+ years"
    text3 = "7+ years of professional experience"
    years = extract_years_experience(text3)
    assert years >= 7, f"Should extract at least 7, got {years}"
    
    # No experience
    text4 = "Fresh graduate looking for opportunities"
    assert extract_years_experience(text4) == 0

def test_extract_education():
    """Test education level extraction."""
    # B.Tech
    text1 = "Education: B.Tech in Computer Science"
    assert extract_education(text1) == 'B.Tech'
    
    # M.Tech
    text2 = "Master of Technology (M.Tech) from IIT"
    assert extract_education(text2) == 'M.Tech'
    
    # MBA
    text3 = "MBA from IIM"
    assert extract_education(text3) == 'MBA'
    
    # B.E.
    text4 = "Bachelor of Engineering (B.E.)"
    assert extract_education(text4) == 'B.E.'
    
    # Default
    text5 = "Some random text"
    assert extract_education(text5) == 'Bachelor'  # Default

def test_extract_location():
    """Test location extraction."""
    # Bengaluru
    text1 = "Location: Bengaluru, Karnataka"
    assert extract_location(text1) == 'Bengaluru'
    
    # Mumbai
    text2 = "Based in Mumbai, India"
    assert extract_location(text2) == 'Mumbai'
    
    # Bangalore (alternative spelling)
    text3 = "Currently in Bangalore"
    assert extract_location(text3) == 'Bengaluru'
    
    # No location
    text4 = "Some text without location"
    assert extract_location(text4) == 'Remote'  # Default

def test_parse_resume_mock():
    """Test resume parsing with mocked PDF."""
    # Create a mock PDF text
    mock_text = """
    John Doe
    Software Engineer
    
    Skills: Python, Java, JavaScript, SQL, React, Docker, AWS
    Experience: 5 years of software development
    Education: B.Tech in Computer Science
    Location: Bengaluru, Karnataka
    """
    
    # Mock pdfplumber
    with patch('resume_parser.pdfplumber') as mock_pdfplumber:
        mock_pdf = MagicMock()
        mock_page = MagicMock()
        mock_page.extract_text.return_value = mock_text
        mock_pdf.pages = [mock_page]
        mock_pdfplumber.open.return_value.__enter__.return_value = mock_pdf
        
        # Create a temporary file path
        with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as tmp:
            tmp_path = tmp.name
        
        try:
            result = parse_resume(tmp_path)
            
            # Verify results
            assert 'skills' in result
            assert len(result['skills']) > 0, "Should extract skills"
            assert result['years_experience'] == 5, "Should extract 5 years"
            assert result['education'] == 'B.Tech', "Should extract B.Tech"
            assert result['location'] == 'Bengaluru', "Should extract Bengaluru"
            assert 'raw_text' in result
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

def test_parse_resume_file_not_found():
    """Test error handling for missing file."""
    with pytest.raises(FileNotFoundError):
        parse_resume("nonexistent_file.pdf")

def test_parse_resume_empty_pdf():
    """Test error handling for empty PDF."""
    with patch('resume_parser.pdfplumber') as mock_pdfplumber:
        mock_pdf = MagicMock()
        mock_page = MagicMock()
        mock_page.extract_text.return_value = ""  # Empty text
        mock_pdf.pages = [mock_page]
        mock_pdfplumber.open.return_value.__enter__.return_value = mock_pdf
        
        with tempfile.NamedTemporaryFile(suffix='.pdf', delete=False) as tmp:
            tmp_path = tmp.name
        
        try:
            with pytest.raises(ValueError, match="Could not extract sufficient text"):
                parse_resume(tmp_path)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

if __name__ == '__main__':
    pytest.main([__file__, '-v'])


