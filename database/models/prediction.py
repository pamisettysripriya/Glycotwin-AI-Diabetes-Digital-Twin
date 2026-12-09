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


class Prediction(Base):

    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)

    digital_twin_id = Column(
        Integer,
        ForeignKey("digital_twins.id"),
        nullable=False
    )

    model_used = Column(String)

    predicted_hba1c = Column(Float)

    diabetes_probability = Column(Float)

    treatment_success_probability = Column(Float)

    predicted_hba1c_improvement = Column(Float)

    complication_probability = Column(Float)

    prediction_confidence = Column(Float)

    ptri_score = Column(Float)

    created_at = Column(
        DateTime,
        default=datetime.utcnow
    )

    digital_twin = relationship(
        "DigitalTwin",
        back_populates="predictions"
    )