# limeox_pre2_MuhammadSaadRauf

# 🚀 LimeoX Pre-Internship 2 — Tasks 

A comprehensive collection of **20 end-to-end tasks and projects** covering Web Scraping, Data Preprocessing, Databases, Exploratory Data Analysis, Feature Engineering, Machine Learning, AutoML, Unsupervised Learning, Reinforcement Learning, Deep Learning, Computer Vision, RAG, AI Agents (MCP), and Agentic Workflows (LangGraph).

**Author:** Muhammad Saad Rauf  
**GitHub:** [@saadrauff](https://github.com/saadrauff)  
**Tasks Repository:** [limeox_pre2_MuhammadSaadRauf](https://github.com/saadrauff/limeox_pre2_MuhammadSaadRauf)  
**Final Project Repository:** [LimeoX-Pre-Internship-2-Final-Project](https://github.com/saadrauff/LimeoX-Pre-Internship-2-Final-Project)

---

## ⚙️ Note on Repository Sorting
GitHub sorts folders alphabetically (`Task 1`, `Task 10`, `Task 2`, `Task 20`). Folder names are kept intact to preserve original submission timestamps; use the ordered breakdown below (1 → 20) for navigation.

---

## 📂 Complete Tasks Breakdown (Task 1 → Task 20)

### 1. Task 1 — [Click here](./Task%201)
* **Overview:** Initial web scraping setup and article discovery pipeline. Implements multi-stage scraping scripts with checkpointing to safely collect and store raw news articles in CSV and Excel formats.
* **Key Files:** `scraper.py`, `scraper_10000.py`, `scraping_100000_articles.py`, `scrap_100000_articles.py`, `sources.txt`, `requirements.txt`, `README.md`, checkpoint & output CSV/XLSX files (`100000_articles.csv`, `100000_articles_scrapping.xlsx`).

### 2. Task 2 (100000 Articles Scraping) — [Click here](./Task%202%20(100000%20Articles%20Scraping))
* **Overview:** Finalized large-scale scraping project delivering 100,000 scraped news articles compiled into structured datasets ready for downstream cleaning and NLP pipelines.
* **Key Files:** `scraping_100000_articles.py`, `articles_100000.csv`, `100000_articles_scrapping.xlsx`, `readme.md`.

### 3. Task 3 (Preprocessing) — [Click here](./Task%203%20(Preprocessing))
* **Overview:** Data cleaning and NLP preprocessing pipeline applied to the 100,000 scraped articles. Handles missing values, text normalization, deduplication, and generates a preprocessing summary report.
* **Key Files:** `preprocessing.py`, `articles_100000.csv`, `final_preprocessed_articles.csv`, `Preprocessed Articles Excel File.xlsx`, `preprocessing_report.txt`, `README.md`.

### 4. Task 4 (Validation) — [Click here](./Task%204%20(Validation))
* **Overview:** Automated data quality validation and repair workflow to detect inconsistencies, malformed records, and missing fields in the dataset, repairing them before categorization.
* **Key Files:** `validation.py`, `repair_data.py`, `README.md`.

### 5. Task 5 (Categorization) — [Click here](./Task%205%20(Categorization))
* **Overview:** Categorizes the preprocessed news articles into structured topic labels with checkpointing support and produces categorized CSV/Excel outputs along with a summary report.
* **Key Files:** `categorization.py`, `categorization_checkpoint.json`, `categorization_report.txt`, `Excel Categorization.xlsx`, `news_categorized.csv`.

### 6. Task 6 (Analysis) — [Click here](./Task%206%20(Analysis))
* **Overview:** Exploratory Data Analysis (EDA) on the scraped and categorized news dataset, visualizing distributions, class balances, text lengths, and key dataset insights.
* **Key Files:** `LimeoX_Exploratory_Data_Analysis_News_Data.ipynb`.

### 7. Task 7 (Database) — [Click here](./Task%207%20(Database))
* **Overview:** Migrates the processed news dataset into a relational **PostgreSQL** database using Python and executes analytical SQL queries for structured storage and retrieval.
* **Key Files:** `import_to_postgres.py`, `database_queries.sql`, `requirements.txt`, `README.md`.

### 8. Task 8 (Feature Engineering) — [Click here](./Task%208%20(Feature%20Engineering))
* **Overview:** Extracts and engineers numerical and text-based features from the scraped news data, builds a reusable feature/classification pipeline (`.pkl`), and exports the engineered dataset.
* **Key Files:** `Feature_Engineering.py`, `LimeoX_Feature_Engineering_Scraped_News.ipynb`, `news_classification_pipeline.pkl`, `news_engineered_features.csv`.

### 9. Task 9 (Machine Learning) — [Click here](./Task%209%20(Machine%20Learning))
* **Overview:** Trains, evaluates, and compares multiple classical machine learning classifiers—including Logistic Regression, Decision Tree, KNN, Random Forest, SVM, and LazyPredict—plus an inference script for predicting article categories.
* **Key Files:** `logistic_regression.py`, `decision_tree.py`, `knn.py`, `random_forest.py`, `svm_model.py`, `lazy_predictor.py`, `compare_models.py`, `predict_article.py`, `preprocessing.py`.

### 10. Task 10 (Best ML Model) — [Click here](./Task%2010%20(Best%20ML%20Model))
* **Overview:** Focuses on selecting and refining the best-performing machine learning model through TF-IDF validation experiments, text classification optimization, and standalone article prediction.
* **Key Files:** `tfidf_validation_experiments.py`, `text_classification.py`, `predict_article.py`.

### 11. Task 11 (Libraries) — [Click here](./Task%2011%20(Libraries))
* **Overview:** Comprehensive benchmark of AutoML Python libraries—**AutoGluon, FLAML, H2O, LazyPredict, PyCaret, and TPOT**—sharing common utilities and comparing their performance side by side (tracked with Git LFS where applicable).
* **Key Files:** `automl_autogluon.py`, `automl_flaml.py`, `automl_h2o.py`, `automl_lazypredict.py`, `automl_pycaret.py`, `automl_tport.py`, `automl_common.py`, `automl_compare.py`.

### 12. Task 12 (Raw Data Libraries) — [Click here](./Task%2012%20(Raw%20Data%20Libraries))
* **Overview:** Evaluates AutoML frameworks (**AutoGluon, FLAML, H2O, LazyPredict, PyCaret, TPOT**) directly on raw/minimally processed data to benchmark automated preprocessing and modeling capabilities.
* **Key Files:** `prepare_data.py`, `run_autogluon.py`, `run_flaml.py`, `run_h2o.py`, `run_lazypredict.py`, `run_pycaret.py`, `run_tpot.py`, `compare_results.py`, `requirements.txt`, `README.md`.

### 13. Task 13 (Unsupervised ML) — [Click here](./Task%2013%20(Unsupervised%20ML))
* **Overview:** Dimensionality reduction using **PCA** combined with unsupervised clustering algorithms (**K-Means, DBSCAN, and Hierarchical Clustering**) and comparative evaluation of cluster quality.
* **Key Files:** `pca_implementation.py`, `pca_kmeans.py`, `pca_dbscan.py`, `pca_hierarchical.py`, `pca_hierarchical_full.py`, `pca_clustering_comparison.py`.

### 14. Task 14 (Reinforcement Learning) — [Click here](./Task%2014%20(Reinforcement%20Learning))
* **Overview:** Implementation of a tabular **Q-Learning** reinforcement learning agent demonstrating state-action value updates, exploration vs. exploitation, and policy convergence.
* **Key Files:** `q_learning.py`.

### 15. Task 15 (Deep Learning) — [Click here](./Task%2015%20(Deep%20Learning))
* **Overview:** Deep learning architectures applied to news classification, implementing both a Multi-Layer Perceptron (**MLP**) and a Bidirectional LSTM (**BiLSTM**) network.
* **Key Files:** `mlp_model.py`, `bilstm_news_classification.py`.

### 16. Task 16 (Sobel Operator) — [Click here](./Task%2016%20(Sobel%20Operator))
* **Overview:** Computer vision implementation of the **Sobel edge-detection operator**, comparing different kernel sizes and stride configurations with a written summary of observations.
* **Key Files:** `sobel_operator.py`, `sobel_kernel_stride_comparison.py`, `summary.txt`.

### 17. Task 17 (RNN & LSTM) — [Click here](./Task%2017%20(RNN%20%26%20LSTM))
* **Overview:** Standalone sequence modeling implementations comparing vanilla Recurrent Neural Networks (**RNN**) and Long Short-Term Memory (**LSTM**) networks.
* **Key Files:** `rnn.py`, `lstm.py`.

### 18. Task 18 (RAG) — [Click here](./Task%2018%20(RAG))
* **Overview:** Retrieval-Augmented Generation (**RAG**) Document Question-Answering system that retrieves relevant document context to answer user queries accurately, accompanied by a project report.
* **Key Files:** `rag_document_qa.py`, `Project Report.pdf`.

### 19. Task 19 (MCP Agent - GDrive, Crawler, DB & Google Search) — [Click here](./Task%2019%20(MCP%20Agent%20-%20GDrive,%20Crawler,%20DB%20%26%20Google%20Search))
* **Overview:** Tool-using AI Agent built with the **Model Context Protocol (MCP)** and Gemini, integrating a custom Google Drive MCP server, web crawler, SQLite student database (`students.db`), and live Google Search.
* **Key Files:** `agent.py`, `gdrive_mcp_server.py`, `students.db`, `requirements.txt`, `.gitignore`.

### 20. Task 20 (LangGraph Workflow) — [Click here](./Task%2020%20(LangGraph%20Workflow))
* **Overview:** Stateful **3-step sequential workflow automation** built with **LangGraph** and the **Gemini API**. Accepts a task title and description in a continuous CLI loop and executes three chained nodes (`Introduction` → `Content` → `Conclusion`) to output a clean Markdown document.
* **Key Files:** `workflow.py`, `.gitignore`.

---

## 🛠️ Tech Stack Summary
* **Core & Scripting:** Python, PowerShell, VS Code, Git / GitHub, Git LFS
* **Data & Databases:** Web Scraping, Pandas, PostgreSQL, SQLite, Excel / CSV
* **Machine Learning & AutoML:** scikit-learn, AutoGluon, FLAML, H2O, LazyPredict, PyCaret, TPOT
* **Deep Learning & CV:** PyTorch, RNN, LSTM, BiLSTM, MLP, Sobel Operator
* **LLMs & Agentic AI:** Gemini API, RAG, Model Context Protocol (MCP), LangChain, LangGraph

---

*Note: Sensitive files (`.env`, OAuth tokens) and virtual environments (`.venv*`) are excluded via `.gitignore` and kept local only.*
