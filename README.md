An Intelligent Fake News Detection System Using Machine Learning

Project Overview
TruthGuard is a machine learning–based web application designed to identify whether a given news article is REAL or FAKE.
The system uses Natural Language Processing (NLP) techniques and supervised learning models to analyze news content and classify its authenticity.
This project aims to help reduce the spread of misinformation by providing an automated and reliable fake news detection mechanism.



Technologies Used

Programming Language: Python

Machine Learning: Logistic Regression

NLP Techniques: TF-IDF Vectorization, Stopword Removal, Stemming

Web Framework: Streamlit

Libraries:

numpy

pandas

scikit-learn

nltk

📂 Dataset

Source: Kaggle – Fake and Real News Dataset

Files Used:

Fake.csv – Fake news articles

True.csv – Real news articles

⚠️ Dataset files are not included in this repository due to size limitations.
Please download them from Kaggle and place them in the project directory.

How to Run the Project
1️⃣ Install Required Packages
pip install numpy pandas scikit-learn nltk streamlit

2️⃣ Download Dataset

Download from Kaggle and place in project folder:

Fake.csv

True.csv

3️⃣ Train the Model
python train_model.py


This will generate:

model.pkl

vectorizer.pkl

4️⃣ Run the Web Application
streamlit run app.py


The application will open automatically in your browser.

