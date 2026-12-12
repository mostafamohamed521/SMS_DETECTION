

def evaluate_with(classify_function, df):
    TP = TN = FP = FN = 0
    for message, actual in zip(df["message"], df["label"]):
        predicted = classify_function(message)
        TP += actual == "spam" and predicted == "spam"
        TN += actual == "ham" and predicted == "ham"
        FP += actual == "ham" and predicted == "spam"
        FN += actual == "spam" and predicted == "ham"
    precision = TP / (TP + FP) if TP + FP else 0
    recall = TP / (TP + FN) if TP + FN else 0
    return {"TP": TP, "TN": TN, "FP": FP, "FN": FN,
            "accuracy": (TP + TN) / len(df), "precision": precision, "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0}

def show(title, r):
    print(f"\n========== {title} ==========")
    print("                 Predicted ham   Predicted spam")
    print(f"Actual ham       {r['TN']:>13}   {r['FP']:>14}")
    print(f"Actual spam      {r['FN']:>13}   {r['TP']:>14}")
    print(f"Accuracy : {r['accuracy']:.4f}")
    print(f"Precision: {r['precision']:.4f}  (of messages we called spam, how many were spam)")
    print(f"Recall   : {r['recall']:.4f}  (of real spam messages, how many we caught)")
    print(f"F1-score : {r['f1']:.4f}")
