"""
Model Evaluation for T2DM Treatment Outcome Prediction.

Evaluates the trained models using:
- MAE
- RMSE
- R2

Also creates a simple prediction-vs-actual plot
for the best model.
"""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)

from preprocessing import UAEPreprocessor


BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_DIR = BASE_DIR / "models"

RESULTS_PATH = (
    MODEL_DIR
    / "uae_model_results.joblib"
)

MODEL_PATH = (
    MODEL_DIR
    / "uae_treatment_outcome_model.joblib"
)

PLOT_PATH = (
    MODEL_DIR
    / "uae_prediction_vs_actual.png"
)


def evaluate_best_model():

    # -----------------------------------------
    # Load test data
    # -----------------------------------------

    processor = UAEPreprocessor()

    (
        X_train,
        X_test,
        y_train,
        y_test,
        _,
    ) = processor.preprocess()

    # -----------------------------------------
    # Load best trained model
    # -----------------------------------------

    model = joblib.load(MODEL_PATH)

    # -----------------------------------------
    # Generate predictions
    # -----------------------------------------

    predictions = model.predict(X_test)

    # -----------------------------------------
    # Calculate metrics
    # -----------------------------------------

    mae = mean_absolute_error(
        y_test,
        predictions,
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions,
        )
    )

    r2 = r2_score(
        y_test,
        predictions,
    )

    print()
    print("=" * 50)
    print("MODEL EVALUATION")
    print("=" * 50)

    print(
        f"MAE  : {mae:.4f}"
    )

    print(
        f"RMSE : {rmse:.4f}"
    )

    print(
        f"R2   : {r2:.4f}"
    )

    # -----------------------------------------
    # Prediction vs Actual plot
    # -----------------------------------------

    plt.figure(
        figsize=(7, 6)
    )

    plt.scatter(
        y_test,
        predictions,
        alpha=0.7,
    )

    minimum = min(
        y_test.min(),
        predictions.min(),
    )

    maximum = max(
        y_test.max(),
        predictions.max(),
    )

    plt.plot(
        [minimum, maximum],
        [minimum, maximum],
        linestyle="--",
    )

    plt.xlabel(
        "Actual Follow-up HbA1c"
    )

    plt.ylabel(
        "Predicted Follow-up HbA1c"
    )

    plt.title(
        "Predicted vs Actual HbA1c"
    )

    plt.tight_layout()

    plt.savefig(
        PLOT_PATH,
        dpi=300,
    )

    plt.close()

    print()
    print(
        f"Plot saved to: {PLOT_PATH}"
    )

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "R2": float(r2),
    }


if __name__ == "__main__":

    evaluate_best_model()