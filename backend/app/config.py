import os
from dotenv import load_dotenv

load_dotenv()

class Settings:
    PROJECT_NAME: str = "CKD Risk Prediction API"
    DATABASE_URL: str = os.getenv("DATABASE_URL", "sqlite:///./ckd.db")
    RISK_THRESHOLD_MEDIUM: float = 0.40
    RISK_THRESHOLD_HIGH: float = 0.70

settings = Settings()
