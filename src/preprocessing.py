"""
Important:
    Only baseline information and treatment assignment are used
    as model inputs. Post-treatment variables are excluded to
    prevent data leakage.
"""

from pathlib import Path

import joblib
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data_loader import DataLoader


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)


class UAEPreprocessor:

    TARGET_COLUMN = "DM-E"

    FEATURE_COLUMNS = [
        "Age",
        "Sex",
        "BMI",
        "DM-B",
        "SBP-B",
        "DBP-B",
        "LDL-B",
        "GFR_Baseline",
        "Creatinine_Basline",
        "Albumin_Basline",
        "Alb-Creat_Basline",
        "Na-Baseline",
        "K-Baseline",
        "Mg-Baseline",
        "Group",
    ]

    def load_data(self):
        return DataLoader.load_uae_t2dm()

    def preprocess(self):

        df = self.load_data()

        # -----------------------------------------
        # Keep only baseline + treatment variables
        # and the follow-up HbA1c target.
        # -----------------------------------------

        required_columns = (
            self.FEATURE_COLUMNS
            + [self.TARGET_COLUMN]
        )

        df = df[required_columns].copy()

        # -----------------------------------------
        # Convert values to numeric
        # -----------------------------------------

        for column in required_columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce",
            )

        # -----------------------------------------
        # Remove rows where the target is missing
        # -----------------------------------------

        df = df.dropna(
            subset=[self.TARGET_COLUMN]
        )

        X = df[self.FEATURE_COLUMNS]

        y = df[self.TARGET_COLUMN]

        # -----------------------------------------
        # Train/Test split
        # -----------------------------------------

        X_train, X_test, y_train, y_test = (
            train_test_split(
                X,
                y,
                test_size=0.20,
                random_state=42,
            )
        )

        # -----------------------------------------
        # Preprocessing
        # -----------------------------------------

        preprocessing_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(
                        strategy="median"
                    ),
                ),
                (
                    "scaler",
                    StandardScaler(),
                ),
            ]
        )

        X_train = preprocessing_pipeline.fit_transform(
            X_train
        )

        X_test = preprocessing_pipeline.transform(
            X_test
        )

        # -----------------------------------------
        # Save preprocessing pipeline
        # -----------------------------------------

        joblib.dump(
            preprocessing_pipeline,
            MODEL_DIR
            / "uae_preprocessor.joblib",
        )

        return (
            X_train,
            X_test,
            y_train,
            y_test,
            preprocessing_pipeline,
        )


if __name__ == "__main__":

    processor = UAEPreprocessor()

    (
        X_train,
        X_test,
        y_train,
        y_test,
        _,
    ) = processor.preprocess()

    print(
        "Training samples:",
        X_train.shape,
    )

    print(
        "Testing samples:",
        X_test.shape,
    )

    print(
        "Features:",
        len(
            processor.FEATURE_COLUMNS
        ),
    )

    print(
        "Target:",
        processor.TARGET_COLUMN,
    )

    print(
        "Preprocessor saved successfully."
    )