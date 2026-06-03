# 🤖 AntiCringe Bot – Social Media Caption Classifier

_Detecting cringe in social media captions using NLP and Machine Learning, with an interactive Gradio web interface._

---

## 📌 Table of Contents
- <a href="#overview">Overview</a>
- <a href="#business-problem">Problem Statement</a>
- <a href="#dataset">Dataset</a>
- <a href="#tools--technologies">Tools & Technologies</a>
- <a href="#project-structure">Project Structure</a>
- <a href="#data-cleaning--preparation">Data Cleaning & Preparation</a>
- <a href="#exploratory-data-analysis-eda">Exploratory Data Analysis (EDA)</a>
- <a href="#model-training--evaluation">Model Training & Evaluation</a>
- <a href="#gradio-app">Gradio App</a>
- <a href="#how-to-run-this-project">How to Run This Project</a>
- <a href="#final-recommendations">Final Recommendations</a>
- <a href="#author--contact">Author & Contact</a>

---
<h2><a class="anchor" id="overview"></a>Overview</h2>

AntiCringe Bot is a binary text classification project that predicts whether a social media caption is *Cringe* or *Not Cringe*. The pipeline covers data preprocessing, TF-IDF feature extraction, training and comparing multiple ML models, and deploying the best model inside an interactive Gradio web UI.

---
<h2><a class="anchor" id="business-problem"></a>Problem Statement</h2>

Social media users often struggle to gauge the tone and relatability of their captions before posting. This project aims to:
- Automatically classify captions as Cringe or Not Cringe
- Compare the performance of multiple ML classifiers on noisy, informal text
- Identify linguistic patterns that distinguish cringe-worthy captions
- Provide users an interactive tool to check and improve their captions instantly

---
<h2><a class="anchor" id="dataset"></a>Dataset</h2>

- Single CSV file: `AntiCringe_Dataset.csv`
- Contains **10,269** labeled social media captions

| Column | Description |
|--------|-------------|
| `Captions` | Raw social media caption text |
| `Labels` | `Cringe` or `Not_Cringe` |

**Label Distribution:**

| Label | Count |
|-------|-------|
| Not_Cringe | 6,090 |
| Cringe | 4,179 |

---
<h2><a class="anchor" id="tools--technologies"></a>Tools & Technologies</h2>

- Python (Pandas, NumPy, Scikit-learn, SciPy, Matplotlib, Seaborn)
- NLP (TF-IDF Vectorization — word-level & character-level)
- Machine Learning (Logistic Regression, LinearSVC, Decision Tree)
- Gradio (Interactive Web UI)
- GitHub

---
<h2><a class="anchor" id="project-structure"></a>Project Structure</h2>

```
anticringe-bot/
│
├── README.md
├── Anticringe_Bot.ipynb          # Main notebook (EDA + training + Gradio UI)
└── AntiCringe_Dataset.csv        # Labeled captions dataset
```

> ⚠️ Both files must be in the **same directory** — the notebook loads the CSV using a relative path.

---
<h2><a class="anchor" id="data-cleaning--preparation"></a>Data Cleaning & Preparation</h2>

- Mapped string labels to numeric: `Cringe → 1`, `Not_Cringe → 0`
- Applied a custom `clean_text()` function:
  - Lowercased all text
  - Removed URLs (`http`, `www`)
  - Removed `@mentions`
  - Stripped `#` hashtag symbols
  - Removed extra whitespace
- Stored cleaned text in a new `clean_caption` column
- Performed an 80/20 stratified train/test split (`random_state=42`)

---
<h2><a class="anchor" id="exploratory-data-analysis-eda"></a>Exploratory Data Analysis (EDA)</h2>

**Class Imbalance Observed:**
- Not_Cringe captions are ~1.46× more frequent than Cringe captions
- Stratified splitting was applied to preserve this ratio in train/test sets

**Text Characteristics:**
- Cringe captions tend to use dramatic, self-aggrandizing, or overused phrases
- Not_Cringe captions are generally simpler and more grounded in tone
- Character-level patterns (exaggerated punctuation, emoji clusters) are key signals

**Feature Engineering:**
- Word TF-IDF: captures vocabulary-level signals (n-grams 1–3, top 10,000 features)
- Char TF-IDF: captures subword/style-level signals (n-grams 3–5, top 5,000 features)
- Both feature sets combined via `scipy.sparse.hstack` for richer representation

---
<h2><a class="anchor" id="model-training--evaluation"></a>Model Training & Evaluation</h2>

Three classifiers were trained and compared on the same combined TF-IDF features:

| Model | Notes |
|-------|-------|
| Logistic Regression | Baseline linear classifier |
| LinearSVC ✅ | Best performer — used in production app |
| Decision Tree | `gini` criterion, `max_depth=20` |

**Metrics evaluated:** Accuracy, Precision, Recall, F1-Score

**Key Finding:**
- LinearSVC outperformed both Logistic Regression and Decision Tree
- A bar chart visualization comparing all three models is included in the notebook

---
<h2><a class="anchor" id="gradio-app"></a>Gradio App</h2>

The final cell of the notebook launches an interactive web app using `gr.Blocks` with custom CSS styling:

**Inputs:**
- ✍️ Free-text caption input box

**Outputs:**
- 🎯 Prediction — `😬 Cringe` or `✨ Not Cringe`
- 📊 Vibe Score — numerical score
- 💡 Suggestion — a short tip to improve the caption

**Built-in example captions to try:**

| Caption | Prediction |
|---------|------------|
| *"Too real for this fake world 😤🌍💯"* | 😬 Cringe |
| *"Living slow, feeling good 🌿🙂"* | ✨ Not Cringe |
| *"Main character energy loading 🎬💖"* | 😬 Cringe |
| *"Simple days, happy heart ☀️🤍"* | ✨ Not Cringe |

---
<h2><a class="anchor" id="how-to-run-this-project"></a>How to Run This Project</h2>

1. Clone the repository:
```bash
git clone https://github.com/Dnyaneshwari1503/anticringe_bot-nlp_based_social_media_text_classifier.git
cd anticringe_bot-nlp_based_social_media_text_classifier
```

2. Install dependencies:
```bash
pip install gradio pandas numpy scikit-learn scipy seaborn matplotlib
```

3. Open and run the notebook top to bottom:
```bash
jupyter notebook Anticringe_Bot.ipynb
```

4. After the last cell executes, Gradio will print a local URL — open it in your browser to use the app.

---
<h2><a class="anchor" id="final-recommendations"></a>Final Recommendations</h2>

- Expand the dataset with more diverse caption styles and languages
- Experiment with transformer-based models (e.g., BERT) for improved contextual understanding
- Add emoji sentiment as an explicit feature for better signal capture
- Incorporate user feedback from the Gradio app to continuously improve the model
- Consider deploying the app to Hugging Face Spaces for public access

---
<h2><a class="anchor" id="author--contact"></a>Author & Contact</h2>

**Dnyaneshwari Shirsath**  
Aspiring Data Scientist
📧 Email: dnyaneshwarishirsath03@gmail.com  
🔗 [LinkedIn](https://www.linkedin.com/in/dnyaneshwari-shirsath-8a1031285)  

