import pandas as pd
import numpy as np
from datetime import datetime, timedelta


def generate_sample_statement(num_rows: int = 80) -> pd.DataFrame:
    np.random.seed(42)
    base_date = datetime(2026, 11, 1)
    
    merchants = [
        ("UPI/432190/SWIGGY/swiggy@ybl/Food", 250, 750),
        ("UPI/882341/ZOMATO/zomato@okaxis/Dinner", 280, 900),
        ("UPI/112233/BLINKIT/blinkit@icici/Groceries", 300, 1200),
        ("UPI/554433/ZEPTO/zepto@ybl/Milk", 180, 600),
        ("POS 441234 DMART HYDERABAD", 800, 2500),
        ("UPI/998877/UBER INDIA/uber@okhdfcbank", 120, 450),
        ("UPI/334455/RAPIDO BIKE/rapido@ybl", 45, 130),
        ("UPI/776655/HPCL PETROL PUMP/hpcl@sbi", 500, 1500),
        ("ECOM/NETFLIX ENTERTAINMENT/SUB", 649, 649),
        ("ECOM/SPOTIFY INDIA/MUSIC", 119, 119),
        ("UPI/667788/JIO FIBER BILL/jio@paytm", 999, 999),
        ("UPI/223344/AIRTEL POSTPAID/airtel@okicici", 599, 599),
        ("UPI/123456/AMAZON PAY RETAIL/amazon@apl", 400, 2800),
        ("UPI/654321/MYNTRA FASHION/myntra@ybl", 700, 3000),
        ("UPI/909090/APOLLO PHARMACY/apollo@axis", 150, 800),
        ("UPI/808080/BOOKMYSHOW/bms@okhdfcbank", 350, 900),
    ]
    
    rows = []
    for i in range(num_rows):
        date = base_date + timedelta(days=int(np.random.randint(0, 50)))
        desc, low, high = merchants[np.random.randint(0, len(merchants))]
        amount = round(float(np.random.uniform(low, high)), 2)
        rows.append({"Date": date.strftime("%Y-%m-%d"), "Description": desc, "Amount": amount})
    
    # Inject 4 realistic unusual spending spikes (Anomalies)
    anomalies = [
        {"Date": "2026-11-18", "Description": "UPI/999111/AMAZON PAY RETAIL/amazon@apl", "Amount": 28499.00},
        {"Date": "2026-11-27", "Description": "UPI/888222/SWIGGY/swiggy@ybl/Party", "Amount": 6850.00},
        {"Date": "2026-12-05", "Description": "POS 990011 ZUDIO TRENT FASHION", "Amount": 12400.00},
        {"Date": "2026-12-14", "Description": "UPI/777333/UNKNOWN MERCHANT/xyz@ybl", "Amount": 19500.00},
    ]
    rows.extend(anomalies)
    
    df = pd.DataFrame(rows)
    df = df.sort_values("Date").reset_index(drop=True)
    return df
