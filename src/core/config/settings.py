from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    """Loaded in from .env file"""

    # Application configuration (with sensible defaults)
    app_name: str = "modular-ml-platform"
    env: str = "dev"
    log_level: str = "INFO"

    # Project configuration (REQUIRED - user must set in .env)
    project_name: str
    project_data_path: str
    llm_provider: str

    # Database configuration (with defaults)
    database_url: str = "sqlite:///modular-ml-platform.db"

    # MLflow configuration (with defaults)
    mlflow_tracking_uri: str = "sqlite:///mlruns.db"
    mlflow_artifact_root: str = "file://./mlruns"
    mlflow_experiment_name: str = "Default"

    # API configuration (with defaults)
    api_url: str = "http://localhost:8000"
    mlflow_ui_url: str = "http://localhost:5000"
    api_model_stage: str = "Production"

    # LLM configuration (optional)
    openrouter_api_key: str | None = None

    class Config:
        env_file = "../.env"  # Look for .env in parent directory (project root)
        case_sensitive = False


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    try:
        return Settings()  # type: ignore[call-arg]  # Pydantic loads from env vars
    except Exception as e:
        raise RuntimeError(
            f"Failed to load settings. Make sure you have created a .env file with required settings:\n"
            f"PROJECT_NAME=your_project\n"
            f"PROJECT_DATA_PATH=path/to/your/data.csv\n"
            f"LLM_PROVIDER=mock\n\n"
            f"Original error: {e}"
        )
