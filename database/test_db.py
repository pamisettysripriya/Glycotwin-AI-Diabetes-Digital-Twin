from database.database import SessionLocal

# Import ALL models so SQLAlchemy knows about every relationship
from database.models.user import User
from database.models.patient import Patient
from database.models.digital_twin import DigitalTwin
from database.models.prediction import Prediction


def test_database():

    db = SessionLocal()

    try:
        # Create a test user
        user = User(
            full_name="Test User",
            email="test@example.com",
            password_hash="test_password",
            role="user",
        )

        db.add(user)
        db.commit()
        db.refresh(user)

        # Create a test patient
        patient = Patient(
            user_id=user.id,
            patient_name="Test Patient",
            age=55,
            gender="Male",
            bmi=29.4,
            hba1c=10.5,
        )

        db.add(patient)
        db.commit()
        db.refresh(patient)

        print("Database test successful.")
        print(f"User ID: {user.id}")
        print(f"Patient ID: {patient.id}")
        print(f"Patient Name: {patient.patient_name}")

    finally:
        db.close()


if __name__ == "__main__":
    test_database()