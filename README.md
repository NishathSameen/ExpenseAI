# ExpenseAI – Personal Expense Categorizer & Anomaly Detector

## About the Project

ExpenseAI is a Python-based project that helps users understand and manage their daily expenses. It automatically categorizes transactions and identifies unusual spending patterns using Machine Learning.

The project takes transaction details from a CSV file, predicts the category of each expense, and detects transactions that look different from normal spending habits.

I developed this project to explore how Machine Learning can be used to solve real-world problems in personal finance.

## Features

- **Automatic Expense Categorization:** Classifies transactions into different categories using Machine Learning.
- **Anomaly Detection:** Identifies unusual transactions and spending patterns.
- **Interactive Dashboard:** Displays expense summaries, charts, and insights.
- **Category-wise Analysis:** Shows how much money is spent in each category.
- **CSV Upload:** Allows users to upload their own transaction data.
- **Download Results:** Users can download the categorized transaction details.
- **Sensitivity Control:** Allows users to adjust how strictly unusual transactions are detected.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Plotly
- TF-IDF
- Random Forest
- Isolation Forest

## Project Structure

```text
expense_ai_detector/
│
├── app.py              # Main Streamlit application
├── ml_pipeline.py      # Machine Learning models
├── sample_data.py      # Sample transaction data
├── requirements.txt    # Required Python libraries
└── README.md           # Project documentation
```

## Expense Categories

The project categorizes transactions into the following groups:

- Food & Dining
- Groceries
- Transit
- Subscriptions
- Bills & Utilities
- Shopping
- Health
- Entertainment
- Transfers & Cash
- Other

## Machine Learning Used

**1. Random Forest Classifier**

Used to predict the category of a transaction based on its description and other available information.

**2. TF-IDF**

Used to convert transaction descriptions into numerical features that can be processed by the Machine Learning model.

**3. Isolation Forest**

Used to identify unusual transactions that may not follow normal spending patterns.

## How to Run the Project

Follow these steps to run the project on your computer.

**Step 1: Clone the repository**

```bash
git clone https://github.com/NishathSameen/expense_ai_detector.git
```

**Step 2: Open the project folder**

```bash
cd expense_ai_detector
```

**Step 3: Install the required libraries**

```bash
pip install -r requirements.txt
```

**Step 4: Run the application**

```bash
streamlit run app.py
```

After running the command, open the local URL displayed in your terminal. Usually, it is:

```text
http://localhost:8501
```

## Input Format

Upload a CSV file containing transaction details with these columns:

| Column | Description |
|---|---|
| Date | Transaction date |
| Description | Transaction details or merchant name |
| Amount | Transaction amount |

## What I Learned

While working on this project, I learned:

- How to work with transaction data using Pandas.
- How to clean and process text data.
- How TF-IDF works for text-based classification.
- How to train and use a Random Forest model.
- How Isolation Forest helps detect unusual data.
- How to create an interactive dashboard using Streamlit and Plotly.
- How Machine Learning can be applied to everyday financial problems.

## Future Improvements

I would like to improve this project by adding:

- More accurate expense classification.
- Support for Excel and PDF files.
- Monthly budget tracking.
- Expense prediction.
- More detailed financial reports.
- A feature to correct wrongly predicted categories.
- Database integration to store transaction history.

## Note

This project is developed for learning and demonstration purposes. The detected unusual transactions are only possible spending anomalies and should not automatically be considered fraudulent.

## Author

**Nishath Sameen**

B.Tech – Artificial Intelligence & Machine Learning

GitHub: [NishathSameen](https://github.com/NishathSameen)

LinkedIn: [Connect with me](linkedin.com/in/nishath-sameen-8320b5375)
