import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.pipeline import Pipeline


# ---------------------------------------------------------
# 1. Text Cleaning for Noisy UPI / Bank Descriptions
# ---------------------------------------------------------
def clean_description(text: str) -> str:
    """Cleans raw UPI/IMPS/NEFT strings to isolate merchant names."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    # Remove common bank prefixes & UPI noise
    text = re.sub(r'\b(upi|imps|neft|rtgs|pos|ecom|pay|to|from|dr|cr|ref|txn|vpa)\b', ' ', text)
    # Remove UPI IDs (@okaxis, @ybl, etc.), long numbers, and special characters
    text = re.sub(r'@[a-z0-9]+', ' ', text)
    text = re.sub(r'\d+', ' ', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    # Collapse multiple spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# ---------------------------------------------------------
# 2. Seed Training Dataset (Makes the app work immediately)
# ---------------------------------------------------------
def get_training_data() -> pd.DataFrame:
    data = [
        # Food & Dining
        ("swiggy order bangalore", "Food & Dining"),
        ("zomato online food delivery", "Food & Dining"),
        ("dominos pizza india", "Food & Dining"),
        ("starbucks coffee", "Food & Dining"),
        ("kfc restaurant hyderabad", "Food & Dining"),
        ("mcdonalds india", "Food & Dining"),
        ("haldiram sweets restaurant", "Food & Dining"),
        ("blinkit grocery instant", "Groceries"),
        ("zepto quick commerce", "Groceries"),
        ("bigbasket supermarket", "Groceries"),
        ("dmart avenue supermarts", "Groceries"),
        ("reliance smart bazaar", "Groceries"),
        # Transit & Fuel
        ("uber india ride", "Transit"),
        ("ola cabs trip", "Transit"),
        ("rapido bike taxi", "Transit"),
        ("hyderabad metro rail", "Transit"),
        ("indian oil petrol pump", "Transit"),
        ("hpcl fuel station", "Transit"),
        ("irctc railway ticket", "Transit"),
        ("redbus ticket booking", "Transit"),
        # Subscriptions & Bills
        ("netflix entertainment subscription", "Subscriptions"),
        ("spotify india music", "Subscriptions"),
        ("amazon prime membership", "Subscriptions"),
        ("youtube premium google", "Subscriptions"),
        ("hotstar disney subscription", "Subscriptions"),
        ("jio fiber broadband bill", "Bills & Utilities"),
        ("airtel postpaid recharge", "Bills & Utilities"),
        ("tsspdcl electricity bill", "Bills & Utilities"),
        ("act fibernet internet", "Bills & Utilities"),
        # Shopping
        ("amazon pay retail shopping", "Shopping"),
        ("flipkart internet private", "Shopping"),
        ("myntra designs fashion", "Shopping"),
        ("ajio reliance retail", "Shopping"),
        ("nykaa e retail cosmetics", "Shopping"),
        ("zudio trent fashion", "Shopping"),
        # Health & Pharmacy
        ("apollo pharmacy medicines", "Health"),
        ("medplus health services", "Health"),
        ("pharmeasy online medicine", "Health"),
        ("cult fit gym membership", "Health"),
        # Entertainment & Transfers
        ("bookmyshow movie tickets", "Entertainment"),
        ("pvr inox cinemas", "Entertainment"),
        ("atm cash withdrawal", "Transfers & Cash"),
        ("p2p transfer friend", "Transfers & Cash"),
    ]
    df = pd.DataFrame(data, columns=["raw_desc", "category"])
    df["clean_desc"] = df["raw_desc"].apply(clean_description)
    return df


# ---------------------------------------------------------
# 3. Train Classifier & Predict Categories
# ---------------------------------------------------------
def train_categorizer():
    train_df = get_training_data()
    model = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=500)),
        ("clf", RandomForestClassifier(n_estimators=150, random_state=42))
    ])
    model.fit(train_df["clean_desc"], train_df["category"])
    return model


def categorize_transactions(df: pd.DataFrame, model: Pipeline) -> pd.DataFrame:
    df = df.copy()
    df["Clean_Description"] = df["Description"].apply(clean_description)
    
    # Predict category and confidence score
    probs = model.predict_proba(df["Clean_Description"])
    classes = model.classes_
    max_probs = np.max(probs, axis=1)
    preds = classes[np.argmax(probs, axis=1)]
    
    # Fallback to "Other" if confidence is very low
    df["Category"] = np.where(max_probs >= 0.22, preds, "Other")
    df["Confidence"] = np.round(max_probs * 100, 1)
    return df


# ---------------------------------------------------------
# 4. Anomaly Detection using Isolation Forest
# ---------------------------------------------------------
def detect_anomalies(df: pd.DataFrame, contamination: float = 0.08) -> pd.DataFrame:
    df = df.copy()
    
    # Feature engineering: Amount + Category Z-score + Log Amount
    cat_stats = df.groupby("Category")["Amount"].agg(["mean", "std"]).reset_index()
    cat_stats["std"] = cat_stats["std"].fillna(1.0).replace(0, 1.0)
    
    df = df.merge(cat_stats, on="Category", how="left")
    df["Category_ZScore"] = (df["Amount"] - df["mean"]) / df["std"]
    df["Log_Amount"] = np.log1p(df["Amount"].clip(lower=0))
    
    features = df[["Amount", "Log_Amount", "Category_ZScore"]].fillna(0)
    
    # Isolation Forest
    iso = IsolationForest(
        n_estimators=150,
        contamination=contamination,
        random_state=42
    )
    preds = iso.fit_predict(features)
    scores = iso.decision_function(features)
    
    df["Anomaly"] = np.where(preds == -1, "Anomaly", "Normal")
    df["Anomaly_Score"] = np.round((scores.max() - scores) / (scores.max() - scores.min() + 1e-9) * 100, 1)
    
    # Cleanup temporary columns
    df.drop(columns=["mean", "std", "Log_Amount"], inplace=True)
    return df
