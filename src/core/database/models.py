from datetime import datetime
from sqlalchemy import Column, Integer, String, Float, Date, JSON
from .connection import Base


class Prediction(Base):
    """
    Log all API inference outputs for monitoring and analysis

    This table captures every prediction made through the FastAPI endpoints, allowing for performance monitoring, A/B testing and feedback collection

    MLflow will handle experiment tracking, model registry and artifacts.
    """

    __tablename__ = "prediction"

    id = Column(Integer, primary_key=True, index=True)

    # Request data
    features = Column(JSON, nullable=False)  # input features as JSON
    prediction = Column(JSON, nullable=False)  # model prediction

    # Model metadata
    model_name = Column(String(100), nullable=True)  # e.g. "my_model_v1"
    model_version = Column(String(50), nullable=True)  # e.g. "v1.0.0"

    # Timing
    created_at = Column(Date, default=datetime.utcnow, index=True)
    prediction_time_ms = Column(Float, nullable=True)  # Processing time for inference

    # Optional feedback for model monitoring
    actual_value = Column(Float, nullable=True)  # Ground truth if available

    def __repr__(self):
        return f"<Prediction(id={self.id}, Model={self.model_name}, Created={self.created_at})>"
