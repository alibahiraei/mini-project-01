import json
import joblib
import pandas as pd
from pathlib import Path

# Load model and scaler
def main ():
    BASE_DIR = Path(__file__).resolve().parent.parent

    model = joblib.load(BASE_DIR / "models" / "model.pkl")  
    scaler = joblib.load(BASE_DIR / "models" / "scal.pkl")

    # Load JSON input
    with open(BASE_DIR / "data" /"input.json", "r") as file:
        data = json.load(file)

    # Define features
    features = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

    # Convert JSON data to DataFrame
    X_new = pd.DataFrame(
        [[data[feature] for feature in features]],
        columns=features
    )

    # Apply scaling
    X_scaled = scaler.transform(X_new)

    # Predict fraud probability
    probability = model.predict_proba(X_scaled)[0,1]
    print(probability)

    # Apply threshold
    threshold = 0.3
    class_id = int(probability >= threshold)

    # Create JSON output
    result = {
        "prediction": "Fraud" if class_id == 1 else "Legitimate",
        "class_id": class_id,
        "probability": round(float(probability), 4),
        "threshold": threshold,
        "status": "success"
    }

    print(json.dumps(result, indent=4))

if __name__ == "__main__" :
    main()

