# 📄 Resume Ranker

Ranks resumes from **0 to 10** for a chosen job role, looking beyond simple keyword matching.

## ✨ Features
- Cleans resume text with NLTK
- Groups related skills for 24 job categories
- Scores skill coverage, role similarity and evidence of real work
- Penalises keyword stuffing
- Accepts PDF and TXT resumes, with an optional job description
- Exports results to CSV

## 🧠 How it works
`Resume → NLTK cleaning → TF-IDF → LSA → KMeans skill clusters → Score`

## 🚀 Getting started
1. Install the libraries: `pip install -r requirements.txt`
2. Download the Kaggle resume dataset (the version with `Resume.csv`) and place the file in a `Resume/` folder
3. Train: `python resume_ranker.py train`
4. Put resumes in a `myresume/` folder, then rank them:

```bash
python resume_ranker.py rank --category CHEF --resumes myresume
```

## 🛠️ Built with
Python · NLTK · scikit-learn · pandas · pypdf

## ⚠️ Limitations
Scores show how closely a resume matches others in the dataset, not how good a candidate is. Use it to support human review, not replace it.
