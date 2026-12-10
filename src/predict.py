import json
import joblib
import pandas as pd
from pathlib import Path

# Load model and scaler
def main ():
    BASE_DIR = Path(__file__).resolve().parent.parent

    model = joblib.load(BASE_DIR / "models" / "model.pkl")  
    scaler = joblib.load(BASE_DIR / "models" / "scal.pkl")
    OUTPUT_PATH = BASE_DIR / "data" / "output.json"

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
    print("X_new\n",X_new)

    # Apply scaling
    X_scaled = scaler.transform(X_new)
    print("X_scaled\n", X_scaled)
    print("=========================")

    # Predict fraud probability
    probability = model.predict_proba(X_scaled)[0,1]
    print("probability\n",probability)
    print("========================")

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

    with open(OUTPUT_PATH, "w") as file:
        json.dump(result, file, indent=4)

    print("Prediction result:")
    print(json.dumps(result, indent=4))
    print(f"\nOutput saved to: {OUTPUT_PATH}")

    

if __name__ == "__main__" :
    main()

