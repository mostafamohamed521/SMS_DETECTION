import pandas as pd

sms_data = pd.read_csv("dataset/spam.csv", encoding="latin-1")
sms_data = sms_data[["v1", "v2"]].copy()
sms_data.columns = ["label", "message"]

if __name__ == "__main__":
    print("\nDATASET ")
    print("Total Messages:", len(sms_data))
    print(sms_data.head())
