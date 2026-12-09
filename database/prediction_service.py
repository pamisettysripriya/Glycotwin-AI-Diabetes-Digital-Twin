from database.database import SessionLocal

from database.models.user import User
from database.models.patient import Patient
from database.models.digital_twin import DigitalTwin
from database.models.prediction import Prediction


def save_prediction(
    digital_twin_id: int,
    model_used: str,
    predicted_hba1c: float,
):
    """
    Save a treatment outcome prediction
    for a Digital Twin.
    """

    db = SessionLocal()

    try:
        # Check Digital Twin
        twin = (
            db.query(DigitalTwin)
            .filter(
                DigitalTwin.id == digital_twin_id
            )
            .first()
        )

        if twin is None:
            raise ValueError(
                f"Digital Twin with ID "
                f"{digital_twin_id} not found."
            )

        # Calculate HbA1c improvement if baseline exists
        baseline_hba1c = twin.patient.hba1c

        improvement = None

        if baseline_hba1c is not None:
            improvement = (
                float(baseline_hba1c)
                - float(predicted_hba1c)
            )

        # Create prediction record
        prediction = Prediction(
            digital_twin_id=digital_twin_id,
            model_used=model_used,
            predicted_hba1c=float(predicted_hba1c),
            predicted_hba1c_improvement=improvement,
        )

        db.add(prediction)
        db.commit()
        db.refresh(prediction)

        return prediction

    finally:
        db.close()


if __name__ == "__main__":

    prediction = save_prediction(
        digital_twin_id=1,
        model_used="Linear Regression",
        predicted_hba1c=9.45,
    )

    print("Prediction saved successfully.")
    print(f"Prediction ID: {prediction.id}")
    print(f"Digital Twin ID: {prediction.digital_twin_id}")
    print(f"Predicted HbA1c: {prediction.predicted_hba1c:.2f}%")
    print(
        f"HbA1c improvement: "
        f"{prediction.predicted_hba1c_improvement:.2f}%"
    )