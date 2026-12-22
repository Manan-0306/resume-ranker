# Resume Ranker

Scores resumes from 0 to 10 for a job category using NLTK, TF-IDF, LSA and KMeans.

## Run
1. pip install -r requirements.txt
2. Download the Kaggle resume dataset and put Resume.csv in a Resume folder
3. python resume_ranker.py train
4. python resume_ranker.py rank --category CHEF --resumes myresume
