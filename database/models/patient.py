from datetime import datetime

from sqlalchemy import (
    Column,
    Integer,
    String,
    Float,
    Boolean,
    ForeignKey,
    DateTime,
)
from sqlalchemy.orm import relationship

from database.database import Base


class Patient(Base):

    __tablename__ = "patients"

    id = Column(Integer, primary_key=True, index=True)

    user_id = Column(Integer, ForeignKey("users.id"))

    patient_name = Column(String)

    age = Column(Integer)

    gender = Column(String)

    bmi = Column(Float)

    hba1c = Column(Float)

    fasting_glucose = Column(Float)

    blood_pressure = Column(String)

    heart_rate = Column(Integer)

    total_cholesterol = Column(Float)

    hdl = Column(Float)

    ldl = Column(Float)

    triglycerides = Column(Float)

    smoking = Column(Boolean)

    alcohol = Column(Boolean)

    physical_activity = Column(String)

    family_history = Column(Boolean)

    years_since_diagnosis = Column(Integer)

    current_medication = Column(String)

    kidney_disease = Column(Boolean)

    hypertension = Column(Boolean)

    clinical_notes = Column(String)

    created_at = Column(
        DateTime,
        default=datetime.utcnow
    )

    user = relationship(
        "User",
        back_populates="patient"
    )

    digital_twins = relationship(
        "DigitalTwin",
        back_populates="patient",
        cascade="all, delete"
    )