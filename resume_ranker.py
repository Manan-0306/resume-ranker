"""Resume ranker: NLTK cleaning, contextual skill clusters (LSA + KMeans), 0-10 score."""
import argparse, glob, os, re
import joblib, nltk, numpy as np, pandas as pd
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

for pkg in ["stopwords", "wordnet"]:
    nltk.download(pkg, quiet=True)

STOP = set(stopwords.words("english")) | set(
    "company month year detail description project experience skill work working "
    "role responsibility team client education exprience ltd pvt january february march "
    "april may june july august september october november december less".split())
LEMMA = WordNetLemmatizer()
ACTIONS = set("built build developed develop designed design implemented implement created create "
              "managed manage led lead analyzed analyse analyze deployed deploy tested test automated "
              "automate improved improve reduced increased delivered maintained configured trained "
              "handled prepared optimized migrated integrated".split())

def tokens(text):
    text = re.sub(r"http\S+|\S+@\S+", " ", str(text).lower())
    words = re.findall(r"[a-z][a-z+#]*(?:\.[a-z]+)*", text)   # keeps c++, c#, node.js
    lemmas = [LEMMA.lemmatize(w) for w in words if w not in STOP]
    return [w for w in lemmas if w not in STOP and (len(w) > 1 or w in ("c", "r"))]

def clean(text):
    return " ".join(tokens(text))

def train(csv, model_path, n_skills=40, n_clusters=5):
    df = pd.read_csv(csv).rename(columns={"Resume_str": "Resume"}).dropna(subset=["Category", "Resume"])
    before = len(df)
    df = df.drop_duplicates(subset=["Resume"]).reset_index(drop=True)
    print(f"{before} rows, {len(df)} unique resumes, {df.Category.nunique()} categories")
    docs = df.Resume.map(clean)
    vec = TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 2), sublinear_tf=True,
                          min_df=2, max_df=0.8, max_features=8000)
    X = vec.fit_transform(docs)
    svd = TruncatedSVD(n_components=min(100, len(df) - 1, X.shape[1] - 1), random_state=42)
    D = normalize(svd.fit_transform(X))          # resume vectors
    T = normalize(svd.components_.T)             # term vectors: similar context = close
    terms = np.array(vec.get_feature_names_out())
    overall = np.asarray(X.mean(axis=0)).ravel()

    model = {"vec": vec, "svd": svd, "categories": {}}
    for cat in sorted(df.Category.unique()):
        idx = np.where(df.Category == cat)[0]
        inside = np.asarray(X[idx].mean(axis=0)).ravel()
        share = np.asarray((X[idx] > 0).mean(axis=0)).ravel()
        weight = np.clip(inside - overall, 0, None) * share   # distinctive AND common in role
        top = [i for i in np.argsort(weight)[::-1][:n_skills] if weight[i] > 0]
        k = min(n_clusters, len(top))
        labels = KMeans(k, n_init=10, random_state=42).fit_predict(T[top])
        clusters = [{terms[i]: float(weight[i]) for i, l in zip(top, labels) if l == c} for c in range(k)]
        info = {"clusters": clusters, "centroid": normalize(D[idx].mean(axis=0, keepdims=True))[0]}
        # calibrate: the 90th percentile resume in this role counts as full marks
        raw = [features(df.Resume[i], info, vec, svd) for i in idx]
        info["ref_cov"] = max(np.percentile([r["coverage"] for r in raw], 90), 1e-6)
        info["ref_sim"] = max(np.percentile([r["similarity"] for r in raw], 90), 1e-6)
        model["categories"][cat] = info
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")

def features(text, info, vec, svd, jd=None):
    doc = f" {clean(text)} "
    v = normalize(svd.transform(vec.transform([doc])))[0]
    weights = {t: w for c in info["clusters"] for t, w in c.items()}
    target = info["centroid"]
    if jd:  # a job description boosts the skills it mentions and shifts the target
        jd_doc = f" {clean(jd)} "
        boost = max(weights.values())
        for t in vec.get_feature_names_out():
            if f" {t} " in jd_doc:
                weights[t] = weights.get(t, 0) + boost * (1.0 if t in weights else 0.3)
        target = normalize([target + 2 * normalize(svd.transform(vec.transform([jd_doc])))[0]])[0]
    found = [t for t in weights if f" {t} " in doc]
    coverage = sum(weights[t] for t in found) / sum(weights.values())

    # evidence: is the skill used in a sentence that describes doing something?
    parts = re.split(r"[\n\r•;]+|(?<=[.!?])\s+", str(text))
    proof = " | ".join(f" {clean(p)} " for p in parts
                       if ACTIONS & set(re.findall(r"[a-z]+", p.lower())))
    evidence = sum(f" {t} " in proof for t in found) / len(found) if found else 0.0

    # stuffing: any one word making up a large share of the resume
    words = doc.split()
    top_share = max((words.count(w) for w in set(words)), default=0) / max(len(words), 1)
    penalty = min(max(top_share - 0.08, 0) * 30, 4.0) if len(words) > 50 else 0.0
    return {"coverage": coverage, "similarity": max(float(v @ target), 0.0),
            "evidence": evidence, "penalty": penalty, "found": found, "weights": weights}

def score(text, category, model, jd=None):
    info = model["categories"][category]
    f = features(text, info, model["vec"], model["svd"], jd)
    cov = min(f["coverage"] / info["ref_cov"], 1)
    sim = min(f["similarity"] / info["ref_sim"], 1)
    s = 10 * (0.5 * cov + 0.3 * sim + 0.2 * min(f["evidence"] / 0.5, 1)) - f["penalty"]
    missing = sorted(set(f["weights"]) - set(f["found"]), key=f["weights"].get, reverse=True)
    return {"score": round(float(np.clip(s, 0, 10)), 1), "coverage": round(cov, 2),
            "similarity": round(sim, 2), "evidence": round(f["evidence"], 2),
            "penalty": round(f["penalty"], 1),
            "matched": ", ".join(sorted(f["found"], key=f["weights"].get, reverse=True)[:8]),
            "missing": ", ".join(missing[:5])}

def find_category(name, model):
    for c in model["categories"]:
        if c.lower() == name.lower():
            return c
    raise SystemExit("Unknown category. Choose from: " + ", ".join(model["categories"]))

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("command", choices=["train", "skills", "rank"])
    ap.add_argument("--data", default="Resume/Resume.csv")
    ap.add_argument("--model", default="model.joblib")
    ap.add_argument("--category")
    ap.add_argument("--resumes", default="resumes", help="folder of .txt or .pdf files")
    ap.add_argument("--jd", help="optional job description text file")
    a = ap.parse_args()
    if a.command == "train":
        return train(a.data, a.model)
    model = joblib.load(a.model)
    if not a.category:
        raise SystemExit("Add --category. Options: " + ", ".join(model["categories"]))
    cat = find_category(a.category, model)
    if a.command == "skills":
        for n, c in enumerate(model["categories"][cat]["clusters"], 1):
            print(f"Cluster {n}: " + ", ".join(sorted(c, key=c.get, reverse=True)))
        return
    jd = open(a.jd, encoding="utf-8").read() if a.jd else None
    rows = []
    for path in glob.glob(os.path.join(a.resumes, "*")):
        if path.lower().endswith(".pdf"):
            from pypdf import PdfReader
            text = "\n".join(p.extract_text() or "" for p in PdfReader(path).pages)
        elif path.lower().endswith(".txt"):
            text = open(path, encoding="utf-8", errors="ignore").read()
        else:
            continue
        rows.append({"file": os.path.basename(path), **score(text, cat, model, jd)})
    if not rows:
        raise SystemExit(f"No .txt or .pdf resumes found in {a.resumes}/")
    out = pd.DataFrame(rows).sort_values("score", ascending=False)
    out.to_csv("ranking.csv", index=False)
    print(out[["file", "score", "coverage", "similarity", "evidence", "penalty"]].to_string(index=False))
    print("\nFull details (matched/missing skills) saved to ranking.csv")

if __name__ == "__main__":
    main()
