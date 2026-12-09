from pathlib import Path
import pandas as pd
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "t2d_digital_twin_complete_treatment_dataset.csv"
class DataLoader:
    @staticmethod
    def load_dataset():
        if not DATA_PATH.exists():
            raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
        return pd.read_csv(DATA_PATH)
if __name__ == "__main__":
    df = DataLoader.load_dataset()
    print(f"Loaded {len(df)} rows and {len(df.columns)} columns")
    print(df.groupby(["treatment_id", "treatment_name"]).size())
