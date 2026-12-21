# Sarcasm_Detection_in_News_Headlines

A text-classification project that predicts whether a news headline is sarcastic and shows the words that influenced the prediction.

## Features

- Predicts **sarcastic (1)** or **non-sarcastic (0)**.
- Displays probabilities for both classes.
- Shows TF-IDF features contributing to the prediction.
- Includes a Jupyter notebook covering data exploration, preprocessing, model comparison, error analysis, and a GRU bonus model.

## Repository structure

```text
.
├── AIML_exit_exam.ipynb
├── app.py
├── preprocessing.py
├── requirements.txt
├── models/
│   └── sarcasm_model.joblib
└── screenshots/
    ├── home.png
    ├── prediction.png
    ├── explanation.png
    └── about.png
```

## Dataset

The notebook uses a JSON Lines dataset with the fields `article_link`, `headline`, and `is_sarcastic`. It contains 26,709 headlines:

- `0`: 14,985 non-sarcastic headlines
- `1`: 11,724 sarcastic headlines

The dataset is not included in this repository. Provide it to the notebook when prompted, and follow the dataset's license and attribution requirements.

## Model and evaluation

The app uses Logistic Regression with TF-IDF unigram and bigram features. Logistic Regression was selected for the app because it provides class probabilities and interpretable feature contributions.

Models were compared on the same held-out test set:

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Linear SVM | 0.8645 | 0.8492 | 0.8405 | 0.8448 | 0.9376 |
| GRU | 0.8577 | 0.8282 | 0.8529 | 0.8403 | 0.9312 |
| Logistic Regression | 0.8579 | 0.8466 | 0.8260 | 0.8362 | 0.9295 |
| Multinomial Naive Bayes | 0.8495 | 0.9007 | 0.7386 | 0.8116 | 0.9373 |

The Linear SVM had the strongest overall test metrics. Logistic Regression is used in the app because it natively supplies probabilities and supports straightforward word-level explanations. The GRU achieved the highest recall but showed signs of overfitting and took about 78 seconds to train in the recorded Colab run.

## Run the Streamlit app locally

Use Python 3.10 or later. From the repository root, create and activate a virtual environment, then install the dependencies.

**Windows:**

```bat
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

**macOS/Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The model file must be at `models/sarcasm_model.joblib`. The app and notebook use the shared preprocessing logic in `preprocessing.py`.

## Run the notebook

Open `AIML_exit_exam.ipynb` in Google Colab. Upload the dataset when prompted and run the notebook cells in order. The optional GRU section uses TensorFlow, which is available in the Colab environment.

## Screenshots

![Home page](screenshots/home.png)

![Prediction page](screenshots/prediction.png)

![Explanation page](screenshots/explanation.png)

![About page](screenshots/about.png)

## Limitations

Sarcasm can depend on context that is not present in a headline. Model probabilities are estimates, not guarantees, and this tool is not a fact-checker. Review uncertain or high-impact predictions before acting on them.
