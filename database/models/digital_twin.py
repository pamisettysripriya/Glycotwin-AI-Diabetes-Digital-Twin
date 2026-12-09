from datetime import datetime

from sqlalchemy import (
    Column,
    Integer,
    Float,
    String,
    DateTime,
    ForeignKey,
)
from sqlalchemy.orm import relationship

from database.database import Base


class DigitalTwin(Base):

    __tablename__ = "digital_twins"

    id = Column(Integer, primary_key=True, index=True)

    patient_id = Column(
        Integer,
        ForeignKey("patients.id"),
        nullable=False
    )

    twin_version = Column(Integer, default=1)

    health_score = Column(Float)

    risk_category = Column(String)

    prediction_confidence = Column(Float)

    clinical_complexity_index = Column(Float)

    current_ptri = Column(Float)

    last_updated = Column(
        DateTime,
        default=datetime.utcnow,
        onupdate=datetime.utcnow
    )

    patient = relationship(
        "Patient",
        back_populates="digital_twins"
    )

    predictions = relationship(
        "Prediction",
        back_populates="digital_twin",
        cascade="all, delete"
    )