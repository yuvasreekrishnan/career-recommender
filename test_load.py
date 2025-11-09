import pickle, os, traceback, numpy as np
from scipy import sparse

ART = os.path.join(os.getcwd(), "artifacts")
print("Artifacts dir:", ART)
print("Files:", os.listdir(ART))

try:
    with open(os.path.join(ART, "model.pkl"), "rb") as f:
        model = pickle.load(f)
    print("Loaded model:", type(model))
except Exception as e:
    print("Error loading model:", e)
    traceback.print_exc()
    raise SystemExit(1)

def load(name):
    p = os.path.join(ART, name)
    print("Loading", name, "->", os.path.exists(p))
    return pickle.load(open(p,"rb"))

try:
    tfidf = load("tfidf_vectorizer.pkl")
    scaler = load("scaler.pkl")
    label_encoder = load("label_encoder.pkl")
    role_profiles = load("role_profiles.pkl")
except Exception as e:
    print("Error loading artifacts:", e)
    traceback.print_exc()
    raise SystemExit(1)

text_profile = "python sql pandas"
print("Sample text_profile:", text_profile)

try:
    X_text = tfidf.transform([text_profile])
    print("X_text shape:", X_text.shape, "type:", type(X_text))
    num = np.array([[1.0]])
    num_scaled = scaler.transform(num)
    print("num_scaled shape:", num_scaled.shape)
    num_sparse = sparse.csr_matrix(num_scaled)
    X = sparse.hstack([X_text, num_sparse], format="csr")
    print("Combined X shape:", X.shape)
except Exception as e:
    print("Error building feature vector:", e)
    traceback.print_exc()
    raise SystemExit(1)

try:
    probs = model.predict_proba(X, [text_profile])
    print("predict_proba returned shape:", np.asarray(probs).shape)
    print("First row (first 10):", np.asarray(probs)[0][:10])
except Exception as e:
    print("Error when calling model.predict_proba:", e)
    traceback.print_exc()
    raise SystemExit(1)

print("SUCCESS: model.predict_proba ran without exception")
