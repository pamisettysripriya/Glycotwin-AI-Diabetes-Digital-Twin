from database.database import SessionLocal

from database.models.user import User
from database.models.patient import Patient
from database.models.digital_twin import DigitalTwin
from database.models.prediction import Prediction


def create_digital_twin(patient_id: int):
    """
    Create a Digital Twin for an existing patient.
    """

    db = SessionLocal()

    try:
        # Find patient
        patient = db.query(Patient).filter(
            Patient.id == patient_id
        ).first()

        if patient is None:
            raise ValueError(
                f"Patient with ID {patient_id} not found."
            )

        # Check existing twins
        existing_twin = (
            db.query(DigitalTwin)
            .filter(
                DigitalTwin.patient_id == patient_id
            )
            .order_by(
                DigitalTwin.twin_version.desc()
            )
            .first()
        )

        if existing_twin:
            next_version = (
                existing_twin.twin_version + 1
            )
        else:
            next_version = 1

        # Create Digital Twin
        twin = DigitalTwin(
            patient_id=patient_id,
            twin_version=next_version,
        )

        db.add(twin)
        db.commit()
        db.refresh(twin)

        return twin

    finally:
        db.close()


if __name__ == "__main__":

    twin = create_digital_twin(1)

    print("Digital Twin created successfully.")
    print(f"Digital Twin ID: {twin.id}")
    print(f"Patient ID: {twin.patient_id}")
    print(f"Twin Version: {twin.twin_version}")