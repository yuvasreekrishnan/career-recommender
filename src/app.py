# src/app.py – FINAL CLEAN VERSION (Top K fixed to 3)

import streamlit as st

# ----------------------------------------------------
# PAGE CONFIG
# ----------------------------------------------------
st.set_page_config(
    page_title="AI Career Recommender",
    layout="wide",
    page_icon="🧭"
)

# ----------------------------------------------------
# HIDE DEFAULT STREAMLIT HEADER
# ----------------------------------------------------
st.markdown(
    """
    <style>
    header {visibility: hidden; height: 0px;}
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------------------------------------------
# SESSION DEFAULTS
# ----------------------------------------------------
if "dark_mode" not in st.session_state:
    st.session_state["dark_mode"] = False

default_state = {
    "skills": "",
    "interests": "",
    "experience": 0,
    "example_choice": "Select example...",
}
for k, v in default_state.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ----------------------------------------------------
# EXAMPLE PROFILE HANDLER
# ----------------------------------------------------
def apply_profile(choice: str) -> None:
    """Fill skills/interests/experience based on example profile."""
    if choice == "Data Scientist - Entry":
        st.session_state["skills"] = "python, machine learning, pandas, numpy"
        st.session_state["interests"] = "data analysis, problem solving"
        st.session_state["experience"] = 0

    elif choice == "ML Engineer - 2 yrs":
        st.session_state["skills"] = "python, docker, aws, tensorflow"
        st.session_state["interests"] = "ml ops, ml infra"
        st.session_state["experience"] = 2

    elif choice == "Data Analyst - Fresher":
        st.session_state["skills"] = "sql, excel, tableau, power bi"
        st.session_state["interests"] = "business analytics"
        st.session_state["experience"] = 0


# If an example is already selected in session, apply it before widgets render
if st.session_state["example_choice"] != "Select example...":
    apply_profile(st.session_state["example_choice"])


# ----------------------------------------------------
# HEADER
# ----------------------------------------------------
st.markdown(
    """
    <div style='max-width:900px;margin:auto;padding:20px 20px 14px 20px;
                background:white;border-radius:14px;
                box-shadow:0 6px 20px rgba(0,0,0,0.06);'>
      <div style='display:flex; align-items:center; justify-content:center; gap:12px;'>
        <div style='width:44px; height:44px; border-radius:10px;
                    background: linear-gradient(135deg,#6ea8fe,#b388ff);
                    display:flex; align-items:center; justify-content:center;
                    color:white; font-weight:700;
                    box-shadow:0 6px 14px rgba(0,0,0,0.1);'>
          AI
        </div>
        <div>
          <div style='font-size:32px; font-weight:700; margin:0;'>
            AI Career Recommendation System
          </div>
          <div style='font-size:13px; color:gray; margin-top:4px;'>
            Simple rule-based demo – Top 3 career matches based on your profile
          </div>
        </div>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    "<div style='color:#b58900; font-size:14px; margin-top:6px;'>"
    "⚠️ Please don’t share sensitive personal information (Aadhaar, bank details, passwords).</div>",
    unsafe_allow_html=True,
)

# ----------------------------------------------------
# MAIN FORM
# ----------------------------------------------------
left, right = st.columns([1.0, 0.45])

with left:
    st.subheader("Profile Details")

    st.text_area("Skills", key="skills", height=100, placeholder="e.g. python, sql, pandas")
    st.text_input("Interests", key="interests", placeholder="e.g. data analysis, problem solving")
    st.number_input("Years of experience", 0, 50, key="experience")

    st.selectbox(
        "Education level",
        ["High School", "Diploma", "B.Sc", "B.Tech", "M.Sc", "M.Tech", "MBA", "PhD"],
    )

    # Keep content_weight slider (it doesn’t break anything)
    content_weight = st.slider("Content weight", 0.0, 1.0, 0.3)
    # Top K is fixed -> ALWAYS 3 recommendations
    top_k = 3
    st.caption("Showing **Top 3** best career matches ⭐")

with right:
    st.markdown("### Upload Resume")
    st.markdown(
        "<div style='color:#b58900; font-size:13px; margin-bottom:6px;'>"
        "Only upload your resume – avoid confidential documents.</div>",
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader("PDF Only", type=["pdf"])

    st.markdown("### Or choose an example profile")
    st.selectbox(
        "Example Profile",
        ["Select example...", "Data Scientist - Entry", "ML Engineer - 2 yrs", "Data Analyst - Fresher"],
        key="example_choice",
        on_change=lambda: apply_profile(st.session_state["example_choice"]),
    )

# ----------------------------------------------------
# RECOMMEND BUTTON
# ----------------------------------------------------
st.markdown("<br>", unsafe_allow_html=True)
center = st.columns([4, 1, 4])[1]

with center:
    can_run = (
        bool(uploaded_file)
        or bool(st.session_state["skills"].strip())
        or st.session_state["example_choice"] != "Select example..."
    )

    clicked = st.button("Recommend Careers", disabled=not can_run)

if not can_run:
    st.caption("ℹ️ Please enter skills, upload a resume, or select an example profile before requesting recommendations.")

# ----------------------------------------------------
# SIMPLE PDF TEXT EXTRACTOR (for demo)
# ----------------------------------------------------
def simple_extract_pdf(file) -> str:
    """Extract raw text from a PDF using PyPDF2 (best-effort)."""
    try:
        from PyPDF2 import PdfReader

        file.seek(0)
        text = ""
        pdf = PdfReader(file)
        for p in pdf.pages:
            text += (p.extract_text() or "")
        return text
    except Exception:
        return ""


# ----------------------------------------------------
# RECOMMENDATIONS
# ----------------------------------------------------
st.markdown("---")
st.subheader("Recommendations")


if clicked:
    with st.spinner("Analyzing your profile and scoring roles..."):

        # Base roles (simple demo logic – not real ML)
        base_roles = [
            ("Data Scientist", "Strong ML + Python-oriented profile with analytical focus."),
            ("Data Analyst", "Profile aligned with analytics, SQL, and BI tools."),
            ("ML Engineer", "Good combination of ML knowledge and engineering skills."),
        ]

        # Build a combined text profile from skills, interests, and resume text
        profile_text = f"{st.session_state['skills']} {st.session_state['interests']}".lower()

        if uploaded_file:
            extracted = simple_extract_pdf(uploaded_file)
            profile_text += f" {extracted.lower()}"

        # Detect design-oriented profiles
        design_keywords = {
            "ui",
            "ux",
            "design",
            "designer",
            "figma",
            "adobe",
            "sketch",
            "wireframe",
            "prototype",
        }
        has_design = any(k in profile_text for k in design_keywords)
        if has_design:
            base_roles.append(("UI/UX Designer", "Strong user-experience and interface design skills."))

        # Simple scoring logic
        results = []
        for role_name, desc in base_roles:
            score = 55  # base score

            if role_name == "UI/UX Designer":
                # boost for design keywords
                for kw in design_keywords:
                    if kw in profile_text:
                        score += 5
            else:
                if "python" in profile_text:
                    score += 10
                if "ml" in profile_text or "machine learning" in profile_text:
                    score += 10
                if "sql" in profile_text:
                    score += 10
                if "excel" in profile_text or "tableau" in profile_text or "power bi" in profile_text:
                    if role_name == "Data Analyst":
                        score += 10

            # small penalty for mismatch example
            if role_name == "Data Scientist" and has_design and "python" not in profile_text:
                score -= 10

            results.append((role_name, score, desc))

        # Sort and keep exactly top_k (3)
        results = sorted(results, key=lambda x: x[1], reverse=True)[:top_k]

    # Display the results as cards
    for role_name, score, desc in results:
        st.markdown(
            f"""
            <div style="
                background:white; padding:14px; margin-bottom:12px;
                border-left:4px solid #4F46E5; border-radius:10px;
                box-shadow:0 4px 12px rgba(0,0,0,0.06);
            ">
                <div style="display:flex; justify-content:space-between;">
                    <b>{role_name}</b>
                    <span style="color:#4F46E5; font-weight:700;">{score}% match</span>
                </div>
                <div style="color:gray; margin-top:6px;">{desc}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

else:
    st.info("Your top 3 career recommendations will appear here once you click **Recommend Careers**.")

