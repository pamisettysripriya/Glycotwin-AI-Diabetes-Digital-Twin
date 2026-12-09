from database.database import Base, engine

# Import all models so SQLAlchemy knows about them
from database.models.user import User
from database.models.patient import Patient
from database.models.digital_twin import DigitalTwin
from database.models.prediction import Prediction
from database.models.profile import SavedProfile


def initialize_database():
    """Create all database tables."""

    Base.metadata.create_all(bind=engine)

    print("Database initialized successfully.")
    print(f"Database location: {engine.url}")


if __name__ == "__main__":
    initialize_database()