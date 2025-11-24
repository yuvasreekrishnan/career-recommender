"""
Resume PDF parser for extracting skills, experience, education, and location.
Uses pdfplumber for text extraction (with PyPDF2 fallback) and simple NLP + keyword matching for information extraction.
"""

# Try to import pdfplumber, fallback to PyPDF2 if not available
pdfplumber = None
PdfReader = None

# Import pdfplumber
try:
    import pdfplumber
    # Verify it's actually importable by accessing a common attribute
    if hasattr(pdfplumber, '__version__'):
        _ = pdfplumber.__version__
    pdfplumber_available = True
except Exception as e:
    pdfplumber = None
    pdfplumber_available = False
    pdfplumber_error = str(e)

# Import PyPDF2
try:
    from PyPDF2 import PdfReader
    # Verify it's actually importable
    if PdfReader is not None:
        PdfReader_available = True
    else:
        PdfReader_available = False
except Exception as e:
    PdfReader = None
    PdfReader_available = False
    PdfReader_error = str(e)

# Only raise error if both are unavailable
if not pdfplumber_available and not PdfReader_available:
    # Provide more detailed error message
    import sys
    error_details = []
    error_details.append(f"Python executable: {sys.executable}")
    error_details.append(f"Python version: {sys.version}")
    if 'pdfplumber_error' in locals():
        error_details.append(f"pdfplumber error: {pdfplumber_error}")
    if 'PdfReader_error' in locals():
        error_details.append(f"PyPDF2 error: {PdfReader_error}")
    
    error_msg = (
        "Neither pdfplumber nor PyPDF2 is available.\n"
        + "\n".join(error_details) + "\n"
        "Please install at least one: pip install pdfplumber PyPDF2\n"
        "Or run: python -m pip install pdfplumber PyPDF2"
    )
    raise ImportError(error_msg)

import re
import os
from typing import Dict, List, Optional

# Try to import Levenshtein, but don't fail if it's missing
try:
    from Levenshtein import distance as levenshtein_distance
except (ImportError, ModuleNotFoundError):
    # Fallback to a simple distance function if Levenshtein is not available
    def levenshtein_distance(s1, s2):
        """Simple Levenshtein distance implementation as fallback."""
        if len(s1) < len(s2):
            return levenshtein_distance(s2, s1)
        if len(s2) == 0:
            return len(s1)
        previous_row = range(len(s2) + 1)
        for i, c1 in enumerate(s1):
            current_row = [i + 1]
            for j, c2 in enumerate(s2):
                insertions = previous_row[j + 1] + 1
                deletions = current_row[j] + 1
                substitutions = previous_row[j] + (c1 != c2)
                current_row.append(min(insertions, deletions, substitutions))
            previous_row = current_row
        return previous_row[-1]

# Common skill keywords (Indian job market focused)
SKILL_KEYWORDS = [
    'python', 'java', 'javascript', 'sql', 'react', 'angular', 'vue', 'node.js',
    'machine learning', 'deep learning', 'tensorflow', 'pytorch', 'scikit-learn',
    'docker', 'kubernetes', 'aws', 'azure', 'gcp', 'jenkins', 'git',
    'html', 'css', 'typescript', 'mongodb', 'postgresql', 'mysql',
    'spring boot', 'django', 'flask', 'express', 'hibernate',
    'selenium', 'testing', 'qa', 'agile', 'scrum', 'jira',
    'tableau', 'power bi', 'excel', 'pandas', 'numpy', 'jupyter',
    'figma', 'adobe xd', 'ui/ux', 'design thinking',
    'seo', 'digital marketing', 'google analytics', 'social media',
    'sales', 'business development', 'crm', 'stakeholder management',
    'project management', 'pmp', 'risk management',
    'hr', 'recruitment', 'talent management',
    'finance', 'accounting', 'sap', 'tally', 'financial analysis',
    'networking', 'ccna', 'cybersecurity', 'penetration testing',
    'android', 'ios', 'react native', 'flutter', 'mobile development'
]

# Education keywords (Indian context)
EDUCATION_KEYWORDS = [
    'b.e.', 'b.tech', 'm.tech', 'mba', 'diploma', 'b.sc', 'm.sc',
    'b.com', 'm.com', 'bba', 'mca', 'bca', 'ph.d', 'phd', 'certificate',
    '12th', '10th', 'bachelor', 'master', 'degree'
]

# Indian city names
INDIAN_CITIES = [
    'bengaluru', 'bangalore', 'hyderabad', 'chennai', 'delhi', 'pune', 'mumbai',
    'kolkata', 'ahmedabad', 'gurgaon', 'gurugram', 'noida', 'jaipur', 'indore',
    'coimbatore', 'kochi', 'chandigarh', 'vadodara', 'baroda', 'nagpur', 'lucknow',
    'visakhapatnam', 'vizag', 'thane', 'remote'
]

# Experience patterns
EXPERIENCE_PATTERNS = [
    r'(\d+)\s*(?:years?|yrs?)\s*(?:of\s*)?experience',
    r'experience[:\s]+(\d+)\s*(?:years?|yrs?)',
    r'(\d+)\+?\s*(?:years?|yrs?)\s*(?:of\s*)?(?:work|professional|industry)',
    r'(\d+)\s*(?:years?|yrs?)\s*(?:in|with)',
]

# Common typos and corrections
TYPO_CORRECTIONS = {
    'pythn': 'python', 'pyton': 'python', 'pytho': 'python',
    'javascrip': 'javascript', 'javascrpt': 'javascript', 'js': 'javascript',
    'machin lerning': 'machine learning', 'ml': 'machine learning',
    'dockr': 'docker', 'docke': 'docker',
    'kubernete': 'kubernetes', 'kubernet': 'kubernetes',
    'reactjs': 'react', 'reac': 'react',
    'managment': 'management', 'mangement': 'management',
    'databse': 'database', 'databas': 'database',
}

def fuzzy_match_skill(text: str, skill: str, threshold: float = 0.8) -> bool:
    """Check if text contains a skill using fuzzy matching."""
    text_lower = text.lower()
    skill_lower = skill.lower()
    
    # Exact match
    if skill_lower in text_lower:
        return True
    
    # Fuzzy match using Levenshtein distance
    words = text_lower.split()
    for word in words:
        if len(word) >= 3 and len(skill_lower) >= 3:
            max_len = max(len(word), len(skill_lower))
            similarity = 1 - (levenshtein_distance(word, skill_lower) / max_len)
            if similarity >= threshold:
                return True
    
    return False

def extract_text_from_pdf(path_or_file) -> str:
    """
    Extract all text from a PDF file.
    First attempts pdfplumber, falls back to PyPDF2 if pdfplumber fails or is unavailable.
    
    Args:
        path_or_file: Path to PDF file (str) or file-like object
        
    Returns:
        Extracted text as string
    """
    # First attempt: pdfplumber (better text extraction)
    if pdfplumber is not None:
        try:
            with pdfplumber.open(path_or_file) as pdf:
                text = "\n".join([page.extract_text() or "" for page in pdf.pages])
            if text.strip():
                return text
        except Exception:
            # Fall through to PyPDF2 if pdfplumber fails
            pass
    
    # Fallback: PyPDF2
    if PdfReader is None:
        raise ValueError("No PDF library available. Please install pdfplumber or PyPDF2: pip install pdfplumber PyPDF2")
    
    try:
        # PyPDF2 can handle both file paths and file-like objects
        reader = PdfReader(path_or_file)
        pages = []
        for page in reader.pages:
            t = page.extract_text() or ""
            pages.append(t)
        text = "\n".join(pages)
        if not text.strip():
            raise ValueError("Could not extract text from PDF. The PDF might be image-based or corrupted.")
        return text
    except Exception as e:
        raise ValueError(f"Error reading PDF with PyPDF2: {str(e)}")

def fix_typos(text: str) -> str:
    """Fix common typos in text."""
    text_lower = text.lower()
    for typo, correct in TYPO_CORRECTIONS.items():
        if typo in text_lower:
            text = re.sub(re.escape(typo), correct, text, flags=re.IGNORECASE)
    return text

def extract_skills(text: str) -> List[str]:
    """Extract skills from resume text."""
    text = fix_typos(text.lower())
    found_skills = []
    
    # Check for each skill keyword
    for skill in SKILL_KEYWORDS:
        if fuzzy_match_skill(text, skill):
            # Normalize skill name
            normalized = skill.lower().strip()
            if normalized not in found_skills:
                found_skills.append(normalized)
    
    # Also look for skills in common sections
    skills_sections = re.findall(
        r'(?:skills?|technical\s+skills?|technologies?|tools?)[:\s]+(.*?)(?:\n\n|\n[A-Z]|$)',
        text,
        re.IGNORECASE | re.DOTALL
    )
    
    for section in skills_sections:
        # Extract comma or bullet-separated skills
        items = re.split(r'[,•\-\n]', section)
        for item in items:
            item = item.strip().lower()
            for skill in SKILL_KEYWORDS:
                if fuzzy_match_skill(item, skill):
                    normalized = skill.lower().strip()
                    if normalized not in found_skills:
                        found_skills.append(normalized)
    
    return found_skills

def extract_years_experience(text: str) -> int:
    """Extract years of experience from resume."""
    text_lower = text.lower()
    
    # Try different patterns
    for pattern in EXPERIENCE_PATTERNS:
        matches = re.findall(pattern, text_lower, re.IGNORECASE)
        if matches:
            try:
                years = int(matches[0])
                # Sanity check: reasonable range
                if 0 <= years <= 50:
                    return years
            except (ValueError, IndexError):
                continue
    
    # Look for total experience in summary/objective
    total_exp_pattern = r'total\s+(?:experience|exp)[:\s]+(\d+)'
    matches = re.findall(total_exp_pattern, text_lower, re.IGNORECASE)
    if matches:
        try:
            years = int(matches[0])
            if 0 <= years <= 50:
                return years
        except (ValueError, IndexError):
            pass
    
    # Default: try to infer from work history dates
    date_pattern = r'(\d{4})\s*[-–]\s*(\d{4}|present|current)'
    date_matches = re.findall(date_pattern, text_lower)
    if date_matches:
        # Rough estimate: assume 2-3 years per job if multiple jobs
        return min(len(date_matches) * 2, 15)
    
    return 0  # Default to 0 if not found

def extract_education(text: str) -> str:
    """Extract education level from resume."""
    text_lower = text.lower()
    
    # Map to Indian education levels
    education_map = {
        'ph.d': 'Ph.D', 'phd': 'Ph.D',
        'm.tech': 'M.Tech', 'mtech': 'M.Tech', 'master of technology': 'M.Tech',
        'mba': 'MBA', 'master of business administration': 'MBA',
        'm.sc': 'M.Sc', 'msc': 'M.Sc', 'master of science': 'M.Sc',
        'm.com': 'M.Com', 'mcom': 'M.Com', 'master of commerce': 'M.Com',
        'b.tech': 'B.Tech', 'btech': 'B.Tech', 'bachelor of technology': 'B.Tech',
        'b.e.': 'B.E.', 'be': 'B.E.', 'bachelor of engineering': 'B.E.',
        'b.sc': 'B.Sc', 'bsc': 'B.Sc', 'bachelor of science': 'B.Sc',
        'b.com': 'B.Com', 'bcom': 'B.Com', 'bachelor of commerce': 'B.Com',
        'bba': 'BBA', 'bachelor of business administration': 'BBA',
        'mca': 'MCA', 'master of computer applications': 'MCA',
        'bca': 'BCA', 'bachelor of computer applications': 'BCA',
        'diploma': 'Diploma',
        'certificate': 'Certificate',
        '12th': '12th Pass', '12th pass': '12th Pass', 'hsc': '12th Pass',
        '10th': '10th Pass', '10th pass': '10th Pass', 'ssc': '10th Pass',
    }
    
    # Check for education keywords
    for keyword, level in education_map.items():
        if keyword in text_lower:
            return level
    
    # Look in education section
    edu_section = re.findall(
        r'(?:education|qualification|academic)[:\s]+(.*?)(?:\n\n|\n[A-Z]|$)',
        text_lower,
        re.IGNORECASE | re.DOTALL
    )
    
    for section in edu_section:
        for keyword, level in education_map.items():
            if keyword in section:
                return level
    
    # Default
    return 'Bachelor'  # Most common in Indian market

def extract_location(text: str) -> str:
    """Extract location (city) from resume."""
    text_lower = text.lower()
    
    # Check for city names
    for city in INDIAN_CITIES:
        if city in text_lower:
            # Normalize city name
            city_map = {
                'bangalore': 'Bengaluru',
                'gurugram': 'Gurgaon',
                'baroda': 'Vadodara',
                'vizag': 'Visakhapatnam'
            }
            return city_map.get(city, city.capitalize())
    
    # Look in address/contact section
    location_patterns = [
        r'(?:location|address|city|based in)[:\s]+([a-z\s]+)',
        r'([a-z\s]+),\s*(?:india|in)',
    ]
    
    for pattern in location_patterns:
        matches = re.findall(pattern, text_lower, re.IGNORECASE)
        for match in matches:
            match_clean = match.strip().lower()
            for city in INDIAN_CITIES:
                if city in match_clean:
                    city_map = {
                        'bangalore': 'Bengaluru',
                        'gurugram': 'Gurgaon',
                        'baroda': 'Vadodara',
                        'vizag': 'Visakhapatnam'
                    }
                    return city_map.get(city, city.capitalize())
    
    return 'Remote'  # Default

def parse_resume(pdf_path: str) -> Dict[str, any]:
    """
    Parse a PDF resume and extract key information.
    
    Args:
        pdf_path: Path to PDF resume file
        
    Returns:
        Dictionary with keys: skills, years_experience, education, location, raw_text
    """
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(f"Resume file not found: {pdf_path}")
    
    # Extract text
    raw_text = extract_text_from_pdf(pdf_path)
    
    if not raw_text or len(raw_text.strip()) < 50:
        raise ValueError("Could not extract sufficient text from PDF")
    
    # Extract information
    skills = extract_skills(raw_text)
    years_experience = extract_years_experience(raw_text)
    education = extract_education(raw_text)
    location = extract_location(raw_text)
    
    return {
        'skills': skills,
        'years_experience': years_experience,
        'education': education,
        'location': location,
        'raw_text': raw_text
    }

if __name__ == '__main__':
    # Test the parser
    import sys
    if len(sys.argv) > 1:
        pdf_path = sys.argv[1]
        try:
            result = parse_resume(pdf_path)
            print("Parsed Resume Information:")
            print("=" * 60)
            print(f"Skills: {', '.join(result['skills'])}")
            print(f"Years of Experience: {result['years_experience']}")
            print(f"Education: {result['education']}")
            print(f"Location: {result['location']}")
            print(f"\nRaw Text (first 500 chars):")
            print(result['raw_text'][:500])
        except Exception as e:
            print(f"Error: {e}")
    else:
        print("Usage: python resume_parser.py <path_to_resume.pdf>")

