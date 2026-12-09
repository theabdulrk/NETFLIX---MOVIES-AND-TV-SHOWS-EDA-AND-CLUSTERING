<h1 align="center">🎬 Netflix Movies & TV Shows Clustering</h1>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikit-learn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Notebook-Jupyter-F37626?logo=jupyter&logoColor=white" alt="Jupyter">
  <img src="https://img.shields.io/badge/Type-Unsupervised%20Learning-red" alt="Unsupervised">
  <img src="https://img.shields.io/badge/License-MIT-green" alt="MIT">
</p>

<p align="center"><b>Exploratory data analysis + text clustering of 7,787 Netflix titles into 12 meaningful content groups.</b></p>

---

## 📌 Table of Contents
1. [Problem Statement](#-problem-statement)
2. [Dataset](#-dataset)
3. [Project Workflow](#-project-workflow)
4. [Key EDA Findings](#-key-eda-findings)
5. [Models & Results](#-models--results)
6. [The 12 Clusters](#-the-12-clusters)
7. [Repository Structure](#-repository-structure)
8. [How to Run](#-how-to-run)
9. [Use the Saved Model](#-use-the-saved-model)
10. [Tech Stack](#-tech-stack)
11. [Future Work](#-future-work)
12. [Author](#-author)

---

## 🎯 Problem Statement
Netflix has thousands of titles but only a few genre tags to organise them. This project:
- explores **what content is available** and **in which countries**,
- checks whether Netflix is **shifting from movies to TV shows**,
- **clusters similar titles** using text-based features (TF-IDF), and
- turns every cluster into a **business strategy** for stakeholders.

## 📂 Dataset
| Item | Details |
|---|---|
| File | `data/NETFLIX_MOVIES_AND_TV_SHOWS_CLUSTERING.csv` |
| Source | Flixable (third-party Netflix search engine), catalogue 2019-2021 |
| Size | 7,787 rows × 12 columns |
| Columns | `show_id, type, title, director, cast, country, date_added, release_year, rating, duration, listed_in, description` |
| Missing | director 30.7%, cast 9.2%, country 6.5%, date_added 0.13%, rating 0.09% |

## 🔄 Project Workflow
```mermaid
flowchart LR
    A[Raw CSV] --> B[Data Cleaning<br/>& Wrangling]
    B --> C[EDA<br/>16 charts + 3 hypothesis tests]
    C --> D[Text Pre-processing<br/>clean + TF-IDF]
    D --> E[Dimensionality Reduction<br/>SVD 100 dims + Normalizer]
    E --> F[Clustering<br/>K-Means / Agglomerative / DBSCAN]
    F --> G[Evaluation<br/>Silhouette, CH, DB]
    G --> H[Cluster Profiling<br/>& Strategies]
    H --> I[Saved Model<br/>+ Recommender]
```

1. **Data cleaning** – fill/ drop missing values, parse dates, split duration, create helper features, cap outliers.
2. **EDA** – 16 charts following the Univariate → Bivariate → Multivariate rule.
3. **Hypothesis testing** – Mann-Whitney U, Chi-square, Welch t-test.
4. **Text pre-processing** – lowercase, remove URLs / digits / punctuation / stop-words, light normalisation.
5. **Vectorisation** – TF-IDF (unigrams + bigrams, 6,000 max features) → Truncated SVD (100 dims) → L2 normalisation.
6. **Modelling** – K-Means, Agglomerative (Ward), DBSCAN with grid-search tuning.
7. **Explainability** – top terms per cluster + surrogate Logistic Regression (98.7% accuracy).
8. **Deployment-ready extras** – joblib model, new-title prediction, cosine-similarity recommender.

## 📊 Key EDA Findings
| Finding | Evidence |
|---|---|
| Netflix is movie-heavy but shifting to series | 69% movies / 31% TV; TV additions grew ~3.8× (2016 → 2020) |
| US dominates supply | 2,877 titles (~37%), then India (956) and UK (576) |
| Strong regional differences | India 92% movies, South Korea 78% TV shows, Japan 68% TV shows |
| Mature audience focus | Adults 45%, Teens 30%, only ~24% kids content |
| Fresh catalogue | 85% of titles released in 2010 or later |
| TV shows are mostly short | 67% have a single season |
| Holiday-heavy additions | December, October, January and November lead; February and spring are quiet |

<p align="center">
  <img src="images/trend_titles_added.png" width="48%" alt="Titles added per year">
  <img src="images/country_type_mix.png" width="48%" alt="Type mix by country">
</p>

### 🧪 Hypothesis tests
| # | Hypothesis | Test | Result |
|---|---|---|---|
| 1 | Movies reach Netflix later than TV shows | Mann-Whitney U | p ≈ 2.8e-82 → reject H0 |
| 2 | Type depends on audience group | Chi-square | χ² = 233, p ≈ 2.9e-49 → reject H0 |
| 3 | Indian movies are longer than US movies | Welch t-test | 126.9 vs 90.7 min, p ≈ 0 → reject H0 |

## 🤖 Models & Results
| Model | Silhouette ↑ | Calinski-Harabasz ↑ | Davies-Bouldin ↓ | Notes |
|---|---|---|---|---|
| **K-Means (k=12, k-means++)** ✅ | **0.099** | **221.7** | 3.01 | Best overall, can predict new titles |
| Agglomerative (Ward, k=12) | 0.069 | 176.3 | 2.93 | Slower, cannot predict new titles |
| DBSCAN | < 0 | very low | – | 10-75% noise, unsuitable for dense text vectors |

Tuning improved K-Means Silhouette from **0.091 → 0.099** and Agglomerative from **0.053 → 0.069**.

> ℹ️ A Silhouette near 0.1 is normal for overlapping text topics (a title can belong to several genres). The clusters are validated by being human-readable and by a surrogate classifier that recovers them with **98.7% accuracy**.

<p align="center">
  <img src="images/elbow_silhouette.png" width="48%" alt="Elbow and silhouette">
  <img src="images/clusters_2d.png" width="48%" alt="Clusters in 2D">
</p>

## 🗂️ The 12 Clusters
| # | Cluster | Titles | Strategy |
|---|---|---|---|
| 0 | Light international movies (comedy, romance) | 523 | Festival / weekend promotions in South Asia |
| 1 | Stand-up comedy specials | 382 | Low-cost steady releases, local-language comedians |
| 2 | Action & adventure movies | 669 | Weekend and blockbuster rows |
| 3 | Family & children's movies | 516 | Holiday campaigns, family plans |
| 4 | International dramas | 990 | Subtitles / dubbing, original dramas |
| 5 | Independent dramas | 586 | Cinephile and awards-season curation |
| 6 | International & crime TV shows | 1,034 | Binge drops, renewals, retention |
| 7 | Documentaries | 780 | Prestige, topic rows (true crime, sport, music) |
| 8 | Kids' TV | 420 | Kids profiles, repeat-view retention |
| 9 | British TV & docuseries | 402 | UK-targeted promotion |
| 10 | Sci-fi & fantasy | 281 | Franchise and fan-community building |
| 11 | US TV, thrillers & reality (broad) | 1,194 | Personalise to split this group further |

<p align="center"><img src="images/cluster_composition.png" width="60%" alt="Cluster composition"></p>

## 📁 Repository Structure
```text
netflix-movies-tv-clustering/
├── data/
│   └── NETFLIX_MOVIES_AND_TV_SHOWS_CLUSTERING.csv
├── notebooks/
│   └── Netflix_Clustering_ML_Submission.ipynb   # full pipeline with outputs
├── docs/
│   ├── CODE_EXPLANATION.md                      # line-by-line explanation
│   └── ROADMAP_AND_GITHUB_GUIDE.md              # plan + VS Code → GitHub steps
├── images/                                      # charts used in this README
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## ▶️ How to Run
**Option A – VS Code / local**
```bash
# 1. Clone
git clone https://github.com/<your-username>/netflix-movies-tv-clustering.git
cd netflix-movies-tv-clustering

# 2. Create a virtual environment
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Open the notebook in VS Code (select the .venv kernel) and click "Run All"
code notebooks/Netflix_Clustering_ML_Submission.ipynb
```

**Option B – Google Colab**
1. Upload the notebook and the CSV (or mount Drive).
2. Run all cells. No extra installs are needed.

⏱️ Full run takes roughly 2 minutes on a normal laptop. The notebook needs **no internet downloads** (no NLTK data), so it runs top to bottom without errors.

## 💾 Use the Saved Model
Running the notebook creates `netflix_cluster_model.joblib` (ignored by Git).
```python
import joblib
model = joblib.load("netflix_cluster_model.joblib")   # dict with tfidf, svd, normalizer, kmeans
```
The notebook's `predict_cluster()` and `recommend()` functions show how to assign a new title to a cluster and find similar titles.

## 🛠️ Tech Stack
`Python` · `pandas` · `NumPy` · `Matplotlib` · `Seaborn` · `SciPy` · `scikit-learn` · `joblib` · `Jupyter`

## 🚀 Future Work
- Add IMDb / Rotten Tomatoes ratings and viewing data
- Try sentence embeddings (BERT / Sentence-Transformers) instead of TF-IDF
- Use cast & director through graph-based features
- Deploy the recommender as a **Streamlit** web app

## 👤 Author
**ABDUL REHMAN KHAN** – BCA - AI/ML, IAGI Degree College
- GitHub: https://github.com/theabdulrk
- LinkedIn: https://www.linkedin.com/in/abdul-rehman-khan-6a03443a4?utm_source=share_via&utm_content=profile&utm_medium=member_android

⭐ If you found this useful, please star the repo!
