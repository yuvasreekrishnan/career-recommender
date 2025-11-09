"""
Streamlit app for Career Recommendation System.
Provides interactive interface for getting career recommendations.
"""

# src/app.py
import streamlit as st
import pickle
import os
import numpy as np
from scipy import sparse

st.set_page_config(page_title="AI Career Recommendation System", layout="wide")
st.markdown("### Debug: app started ✅")


ARTIFACTS_DIR = os.path.join(os.path.dirname(__file__), "..", "artifacts")
ARTIFACTS_DIR = os.path.normpath(os.path.join(os.path.dirname(__file__), "../artifacts"))

# Safe loader with clear errors
def load_artifact(name):
    path = os.path.join(ARTIFACTS_DIR, name)
    if not os.path.exists(path):
        st.error(f"Missing artifact: {name} in {ARTIFACTS_DIR}")
        raise FileNotFoundError(path)
    with open(path, "rb") as f:
        return pickle.load(f)

@st.cache_resource
def load_model_and_artifacts():
    # Ensure train.py is importable as the original pickling context.
    import sys
    # train.py lives in the same folder as this file (src/)
    src_dir = os.path.dirname(__file__)
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    # Import train so classes (HybridCareerRecommender) are available during unpickle.
    try:
        import train  # noqa: F401
        # Expose train module as __main__ so pickles created when train.py was __main__ resolve.
        sys.modules["__main__"] = train
    except Exception as e:
        # If import fails, raise so the app shows the error (we'll see it in the UI)
        raise RuntimeError(f"Failed to import train.py for unpickling: {e}")

    # Now load artifacts (these will unpickle into train.HybridCareerRecommender successfully)
    model = load_artifact("model.pkl")
    tfidf_vectorizer = load_artifact("tfidf_vectorizer.pkl")
    scaler = load_artifact("scaler.pkl")
    label_encoder = load_artifact("label_encoder.pkl")
    role_profiles = load_artifact("role_profiles.pkl")  # dict role -> vector
    roles_list = load_artifact("roles_list.pkl")
    return model, tfidf_vectorizer, scaler, label_encoder, role_profiles, roles_list


import traceback

try:
    model, tfidf_vectorizer, scaler, label_encoder, role_profiles, roles_list = load_model_and_artifacts()
except Exception as e:
    # show the error and full traceback inside the app so we can debug
    st.error("Error loading artifacts: " + str(e))
    tb = traceback.format_exc()
    st.text_area("Traceback", tb, height=300)
    print(tb)
    st.stop()

# Attach artifacts to the model object (helps unpickled model behave in app)
try:
    if getattr(model, "label_encoder", None) is None:
        model.label_encoder = label_encoder
    if getattr(model, "tfidf_vectorizer", None) is None:
        model.tfidf_vectorizer = tfidf_vectorizer
    if getattr(model, "scaler", None) is None:
        model.scaler = scaler
    # role_profiles may be a dict mapping role->vector; attach it
    if getattr(model, "role_profiles", None) is None:
        model.role_profiles = role_profiles
    if getattr(model, "roles_list", None) is None:
        model.roles_list = roles_list
except Exception as _e:
    st.error("Failed to attach artifacts to model: " + str(_e))
    st.text_area("Attach error traceback", traceback.format_exc(), height=300)
    print(traceback.format_exc())
    st.stop()


st.title("💼 AI Career Recommendation System")
st.write("Get personalized career recommendations based on your skills, interests and experience.")

# Example profiles for quick fill
EXAMPLES = {
    "Data Science Aspirant": {
        "skills": "python, machine learning, sql, pandas, numpy, jupyter",
        "interests": "data analysis, machine learning, problem solving",
        "experience": 2,
        "education": "Bachelor"
    },
    "Software Engineer": {
        "skills": "javascript, react, node.js, html, css, git",
        "interests": "web development, innovation, technology trends",
        "experience": 3,
        "education": "Bachelor"
    },
    "Career Changer (Analytics)": {
        "skills": "python, sql, excel, analytics",
        "interests": "data analysis, business strategy",
        "experience": 5,
        "education": "Bachelor"
    }
}

with st.expander("📚 Example Profiles", expanded=False):
    for name, p in EXAMPLES.items():
        st.markdown(f"**{name}**")
        st.write(f"- Skills: {p['skills']}")
        st.write(f"- Interests: {p['interests']}")
        st.write(f"- Experience: {p['experience']} years")
        if st.button(f"Use '{name}'", key=f"use_{name}"):
            st.session_state["skills"] = p["skills"]
            st.session_state["interests"] = p["interests"]
            st.session_state["experience"] = p["experience"]
            st.session_state["education"] = p["education"]
            st.experimental_rerun()

# Inputs section
col1, col2 = st.columns([2, 1])
with col1:
    skills = st.text_area("Skills (comma separated)", value=st.session_state.get("skills", ""), placeholder="e.g. python, sql, pandas")
    interests = st.text_input("Interests (comma separated)", value=st.session_state.get("interests", ""))
with col2:
    experience = st.number_input("Years of experience", min_value=0, max_value=50, value=st.session_state.get("experience", 1))
    education = st.selectbox("Education level", ["High School", "Diploma", "Bachelor", "Master", "PhD"], index=2, key="education")

# Controls
col_a, col_b = st.columns([1, 2])
with col_a:
    content_weight = st.slider("Content weight (blend)", min_value=0.0, max_value=1.0, value=0.3, step=0.05)
    top_k = st.slider("Top K roles", 1, 5, 3)
with col_b:
    run_button = st.button("🔎 Recommend careers")

def build_text_profile(skills, interests):
    # simple combine - matches preprocessing used in training
    return (str(skills) + " " + str(interests)).strip()

def make_feature_vector(text_profile, experience_value):
    # TF-IDF for text
    X_text = tfidf_vectorizer.transform([text_profile])  # sparse
    # numeric features (years)
    num = np.array([[experience_value]], dtype=float)
    num_scaled = scaler.transform(num)  # scaler expects 2D
    num_sparse = sparse.csr_matrix(num_scaled)
    # hstack to match training feature layout
    X = sparse.hstack([X_text, num_sparse], format="csr")
    return X

def show_recommendations(skills_text, interests_text, experience_value, top_k, content_weight):
    st.subheader("🔎 Recommendations")
    text_profile = build_text_profile(skills_text, interests_text)
    X = make_feature_vector(text_profile, experience_value)

    # update model's content weight if exists
    try:
        if hasattr(model, "content_weight"):
            model.content_weight = float(content_weight)
    except Exception:
        pass

    # get predictions
    probs = model.predict_proba(X, [text_profile])
    probs_row = probs[0]
    # map indices -> role names using labels saved internally in model or label_encoder
    # If model stores label encoder, use it. Fallback to label_encoder artifact.
    if hasattr(model, "label_encoder") and model.label_encoder is not None:
        le = model.label_encoder
    else:
        le = label_encoder

    role_names = le.inverse_transform(np.arange(len(probs_row)))
    # sort
    top_idx = np.argsort(probs_row)[-top_k:][::-1]
    results = [(role_names[i], float(probs_row[i])) for i in top_idx]

    # Display
    for role, score in results:
        st.markdown(f"### {role} — **{score:.2f}**")
        # explanation: top contributing skills (if model implements it)
        try:
            contrib = model.get_top_contributing_skills(text_profile, role, top_n=5)
        except Exception:
            contrib = []
        if contrib:
            st.write("Top contributing features:")
            for feat, val in contrib:
                st.write(f"- {feat} ({val:.4f})")
        st.write("---")

if run_button:
    if not skills and not interests:
        st.warning("Please enter skills or interests before recommending.")
    else:
        show_recommendations(skills, interests, experience, top_k, content_weight)

st.markdown("---")
st.write("Built with ❤️ — enter your skills and click Recommend.")
