# Mining Risk Narratives in 10-K Filings (2015–2024)

NLP analysis of **Item 1A – Risk Factors** disclosures from SEC Form 10-K filings of large U.S. companies across **Technology, Finance, and Healthcare**, covering a full decade (pre-COVID, COVID, post-COVID).

The pipeline scrapes filings from SEC EDGAR, extracts the Item 1A section, and applies topic modeling (LDA), financial sentiment analysis (Loughran-McDonald), readability metrics, named-entity recognition, and sector classification to answer how corporate risk language differs by industry and how it has changed over time.

> Final project for **IS 567 – Text Mining**, University of Illinois Urbana-Champaign (Fall 2025) · Prisha Singhania

---

## Research Questions

| # | Question |
|---|----------|
| RQ1 | What are the primary risk themes disclosed in 10-K Item 1A sections? |
| RQ2 | How do risk themes differ across industry sectors? |
| RQ3 | How have risk disclosures evolved from 2015 to 2024? |
| RQ4 | What linguistic patterns characterize risk disclosures? |
| RQ5 | Can text features predict a company's industry sector? |

## Key Findings

- **12 distinct risk topics** (LDA, k chosen by c_v coherence = **0.601**; mean topic-assignment confidence 0.93).
- **Themes are highly sector-specific**: χ² = 707.91, p < 0.001. Every topic is dominated by a single sector (e.g. *Enterprise Software/Cloud* → Technology 100%, *Drug Development/Regulatory* → Healthcare 98%).
- **Risk language got *less* severe over time.** From 2015 to 2024, the Loughran-McDonald ratios fell: negative −37%, uncertainty −48%, litigious −28%, constraining −25%. This contradicts the hypothesis that risk language would intensify.
- **Emerging risks grew sharply** (mentions 2015 → 2024, all trends p < 0.05):

  | Risk category | 2015 | 2024 | Growth |
  |---|---:|---:|---:|
  | Pandemic & Health Crisis | 91 | 650 | +614% |
  | Climate & ESG | 161 | 1,041 | +547% |
  | Geopolitical | 259 | 993 | +283% |
  | Cybersecurity | 324 | 1,162 | +259% |
  | AI & Machine Learning | 6,670 | 13,955 | +109% |

- **Disclosures are very hard to read**: mean Flesch Reading Ease 13.6, Flesch-Kincaid grade 18.5, Gunning Fog 21.9, average sentence length 36 words.
- **Sector prediction**: a Random Forest trained on stylistic and sentiment features reaches **51.2%** accuracy (5-fold CV), above the 33% three-class baseline.

Full write-up: [reports/03-final-report.pdf](reports/03-final-report.pdf) · Slides: [reports/04-presentation.pdf](reports/04-presentation.pdf)

---

## Dataset

| | |
|---|---|
| Source | [SEC EDGAR](https://www.sec.gov/edgar), Form 10-K |
| Section | Item 1A – Risk Factors (extracted by regex between `Item 1A` and `Item 1B`) |
| Period | Fiscal years 2015–2024 (up to 10 filings per company) |
| Companies | 45 targeted (15 per sector); 44 returned filings (no Citigroup data was retrieved) |
| Documents | **397** analyzed Item 1A sections: Technology 128 · Finance 130 · Healthcare 139 |
| Size | Mean 19,325 words per section (range 40–60,384) |

Raw extracted text lives in [`notebooks/SEC-company-data/<Company>/<accession-number>.txt`](notebooks/SEC-company-data), and per-document metadata is in [`notebooks/data_summary.csv`](notebooks/data_summary.csv).

<details>
<summary>Companies by sector</summary>

- **Technology:** Apple, Microsoft, Alphabet, Amazon, Meta Platforms, Tesla, NVIDIA, Intel, AMD, IBM, Oracle, Salesforce, Adobe, Cisco Systems, Broadcom
- **Finance:** JPMorgan Chase, Bank of America, Citigroup\*, Wells Fargo, Goldman Sachs, Morgan Stanley, Charles Schwab, BlackRock, American Express, Visa, Mastercard, Discover Financial, Capital One, MetLife, Prudential
- **Healthcare:** Pfizer, Johnson & Johnson, Merck, Moderna, AbbVie, Bristol Myers Squibb, Amgen, Gilead Sciences, Eli Lilly, Biogen, Regeneron, CVS Health, UnitedHealth, Anthem, Humana

\* No filings were retrieved.
</details>

---

## Methodology

The pipeline runs as seven notebooks, each reading the previous one's outputs:

| Notebook | Stage | What it does | Main outputs |
|---|---|---|---|
| [`_0_…Data_Scraping`](notebooks/_0_Final_Project_Data_Scraping.ipynb) | Collection | EDGAR crawler with SEC-compliant rate limiting; strips HTML and extracts Item 1A | `SEC-company-data/` |
| [`_1_…Data_Exploration`](notebooks/_1_Final_Project_Data_Exploration.ipynb) | EDA | Builds the corpus DataFrame; length and sentence stats; sector/year coverage heatmap | `df_phase1.pkl`, `data_summary.csv` |
| [`_2_…Text_Preprocessing`](notebooks/_2_Final_Project_Text_Preprocessing.ipynb) | Features | Cleaning and NLTK tokenization (keeps risk terms like *may, could, adverse*); TF-IDF (5k features, 1–2 grams); Gensim BoW; `all-MiniLM-L6-v2` embeddings (384-d) | `tfidf_*.pkl`, `gensim_*`, `document_embeddings.npy`, `df_phase2*.pkl` |
| [`_3_…Topic Modeling`](notebooks/_3_Final_Project_Text_Topic%20Modeling.ipynb) | Topics | LDA grid search over k ∈ {5, 8, 10, 12, 15, 20} scored by c_v coherence; manual topic labels; sector × topic χ² test; topic trends by year | `lda_model_optimal.model*`, `topic_by_sector.csv`, `topic_by_year.csv` |
| [`_4_…Text_NLP_Analysis`](notebooks/_4_Final_Project_Text_NLP_Analysis.ipynb) | NLP | Loughran-McDonald sentiment (negative, uncertainty, litigious, constraining); 5 readability indices (`textstat`); spaCy NER; keyword evolution; TF-IDF similarity | `df_phase4.pkl` |
| [`_5_…Text_Validation`](notebooks/_5_Final_Project_Text_Validation.ipynb) | Validation | Random Forest sector classifier and feature importance; statistical tests; summary tables | `research_questions_answers.csv`, `sector_comparison_table.csv`, `phase5_master_summary.csv` |
| [`_6_…Advanced_Analysis`](notebooks/_6_Final_Project_Advanced_Analysis.ipynb) | Extensions | Sector-specific LDA models (k = 8); embedding K-means clustering vs. LDA (ARI/NMI); emerging-risk growth; qualitative topic validation | `sector_models/`, `emerging_risks_growth.csv`, `sector_model_comparison.csv` |

Rendered copies of every notebook, with all outputs and figures, are in [`exports/html/`](exports/html) and [`exports/pdf/`](exports/pdf). You can read them without running anything.

---

## Repository Structure

```
.
├── README.md
├── requirements.txt
├── notebooks/                    # Pipeline: run _0 → _6 from this folder
│   ├── _0_ … _6_*.ipynb
│   ├── SEC-company-data/         # Raw Item 1A text, one folder per company (430 files)
│   ├── sector_models/            # Per-sector LDA models, dictionaries, corpora, topic labels
│   ├── checkpoints/              # Cached LDA grid-search results
│   ├── lda_model_optimal.model*  # Final global LDA model (k = 12)
│   ├── gensim_dictionary.dict, gensim_corpus.mm*
│   ├── tfidf_vectorizer.pkl, tfidf_matrix.pkl
│   ├── document_embeddings.npy
│   └── *.csv                     # Result tables (see below)
├── exports/
│   ├── html/                     # Notebooks rendered with outputs
│   └── pdf/
└── reports/
    ├── 01-proposal.pdf
    ├── 02-progress-report.pdf
    ├── 03-final-report.pdf
    ├── 04-presentation.pdf
    └── 04-presentation.pptx
```

### Result tables (`notebooks/*.csv`)

| File | Contents |
|---|---|
| `data_summary.csv` | Company, CIK, year, sector, word/char/sentence counts per filing |
| `phase3_summary_statistics.csv` | Topic-model summary (k, coherence, χ²) |
| `topic_by_sector.csv` / `topic_by_year.csv` | Topic prevalence (%) by sector and by year |
| `topic_summary_table.csv` | Per-topic document count, dominant sector, sentiment, readability |
| `topic_qualitative_validation.csv` | Topic label vs. expected sector check |
| `sector_comparison_table.csv` | Sentiment, readability, and lexical diversity by sector |
| `sector_model_comparison.csv` | Coherence of global vs. per-sector LDA models |
| `emerging_risks_growth.csv` | 2015 → 2024 growth and trend significance of emerging risks |
| `research_questions_answers.csv` | One-line answer and evidence per research question |
| `phase5_master_summary.csv` | Headline metrics for the whole study |

> **Not included:** `df_phase1–4.pkl` and `df_phase2_with_embeddings.pkl`, the intermediate DataFrames. Most are ~220 MB, over GitHub's 100 MB file limit. Running the notebooks in order recreates them.

---

## Reproducing the Analysis

```bash
git clone https://github.com/prishadsinghania/10K-Risk-Analysis-Item1A.git
cd 10K-Risk-Analysis-Item1A

python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -c "import nltk; [nltk.download(p) for p in ('punkt', 'punkt_tab', 'stopwords')]"

cd notebooks
jupyter notebook
```

Run the notebooks in order from inside `notebooks/`. They use relative paths.

- **Skip scraping:** the extracted filings are already in `SEC-company-data/`, so you can start at `_1_`.
- **If you do re-scrape:** SEC EDGAR requires a descriptive `User-Agent`. Replace the one in `_0_` with your own name and email.
- `_2_` downloads the sentence-transformers model on first run. The LDA grid search in `_3_` loads cached results from `checkpoints/` when available.

---

## Tech Stack

Python · pandas · NumPy · SciPy · NLTK · spaCy · Gensim · scikit-learn · sentence-transformers · textstat · BeautifulSoup · Matplotlib · Seaborn

## References

- Loughran, T. & McDonald, B. (2011). When is a liability not a liability? Textual analysis, dictionaries, and 10-Ks. *Journal of Finance*.
- Blei, D., Ng, A. & Jordan, M. (2003). Latent Dirichlet Allocation. *JMLR*.
- Li, F. (2008). Annual report readability, current earnings, and earnings persistence. *Journal of Accounting and Economics*.
- Bao, Y. & Datta, A. (2014). Simultaneously discovering and quantifying risk types from textual risk disclosures. *Management Science*.

Full reference list in the [final report](reports/03-final-report.pdf).
