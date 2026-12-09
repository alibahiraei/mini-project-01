
from pathlib import Path
import pandas as pd

from sklearn.model_selection import train_test_split


# 1. Define project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "creditcard.csv"

TEST_SIZE = 0.2
RANDOM_STATE = 42


def main():

    # 2. Load dataset
    df = pd.read_csv(DATA_PATH)

    print("Dataset Shape:", df.shape)

    # 3. Analyze dataset structure
    print("\nDataset Information:")
    df.info()

    # 4. Calculate descriptive statistics
    print("\nDescriptive Statistics:")
    print(df.describe())

    # 5. Check missing values
    print("\nTotal Missing Values:", df.isnull().sum().sum())

    # 6. Analyze class distribution
    print("\nClass Distribution:")
    print(df["Class"].value_counts().sort_index())

    print("\nClass Percentages:")
    print(
        (df["Class"].value_counts(normalize=True).sort_index() * 100).round(4)
    )

    # 7. Separate Features and Target
    X = df.drop("Class", axis=1)
    y = df["Class"]

    print("\nFeatures Shape:", X.shape)
    print("Target Shape:", y.shape)

    # 8. Split dataset into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE
    )

    # 9. Check split results
    print("\nTraining Data Shape:", X_train.shape)
    print("Testing Data Shape:", X_test.shape)

    print("\nTraining Class Distribution (%):")
    print((y_train.value_counts(normalize=True).sort_index() * 100).round(4))

    print("\nTesting Class Distribution (%):")
    print((y_test.value_counts(normalize=True).sort_index() * 100).round(4))


if __name__ == "__main__":
    main()

