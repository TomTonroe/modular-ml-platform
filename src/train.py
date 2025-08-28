"""Training script with MLflow integration and automatic project discovery.

Usage:
    python -m train --list                    # List available tasks
    python -m train --task your_task          # Train a model
    python -m train --task your_task --register-model

To adapt for a new project:
1. Create data/{project}_loader.py with load_{project}_data() function
2. Create models/{project}_models.py with AVAILABLE_TASKS dict and train_task() function  
3. Set PROJECT_NAME={project} in .env file

The script automatically discovers and loads project components.
"""

import argparse
import sys
import json
import importlib
from pathlib import Path
from datetime import datetime
from typing import Optional

import mlflow
import mlflow.sklearn
import joblib

from core.config.settings import get_settings


def get_project_components(settings):
    """
    Dynamically import project-specific components based on naming conventions.

    Conventions:
    - Data loader: load_{project}_data() in data/{project}_loader.py
    - Models: train_task() and AVAILABLE_TASKS in models/{project}_models.py

    Args:
        settings: Application settings containing project_name

    Returns:
        tuple: (load_data_function, train_task_function, available_tasks_dict)

    Raises:
        ImportError: If required modules or functions are not found
    """
    project_name = settings.project_name

    try:
        # Import data loader module
        loader_module_name = f"data.{project_name}_loader"
        loader_module = importlib.import_module(loader_module_name)

        # Get loader function using strict convention
        loader_function_name = f"load_{project_name}_data"
        if not hasattr(loader_module, loader_function_name):
            raise AttributeError(
                f"Module '{loader_module_name}' must have function '{loader_function_name}()'\n"
                f"Expected signature: {loader_function_name}(data_source, nrows=None) -> pd.DataFrame"
            )
        load_data_fn = getattr(loader_module, loader_function_name)

        # Import models module
        models_module_name = f"models.{project_name}_models"
        models_module = importlib.import_module(models_module_name)

        # Get required components from models module
        if not hasattr(models_module, "train_task"):
            raise AttributeError(
                f"Module '{models_module_name}' must have 'train_task' function\n"
                f"Expected signature: train_task(task, df, artifacts_root, **kwargs) -> Path"
            )

        if not hasattr(models_module, "AVAILABLE_TASKS"):
            raise AttributeError(
                f"Module '{models_module_name}' must have 'AVAILABLE_TASKS' dictionary\n"
                f"Expected format: AVAILABLE_TASKS = {{'task_name': 'description', ...}}"
            )

        train_task_fn = models_module.train_task
        available_tasks = models_module.AVAILABLE_TASKS

        return load_data_fn, train_task_fn, available_tasks

    except ImportError as e:
        print(f"Error: Could not import required modules for project '{project_name}'")
        print("Make sure you have created:")
        print(f"  - data/{project_name}_loader.py with load_{project_name}_data() function")
        print(
            f"  - models/{project_name}_models.py with train_task() function and AVAILABLE_TASKS dict"
        )
        print(f"  - Set PROJECT_NAME={project_name} in .env file")
        print(f"\nOriginal error: {e}")
        raise
    except AttributeError as e:
        print("Error: Missing required functions in project modules")
        print(f"{e}")
        raise


def setup_mlflow(experiment_name: Optional[str] = None):
    """Configure MLflow tracking URI and experiment."""
    settings = get_settings()
    tracking_uri = settings.mlflow_tracking_uri
    mlflow.set_tracking_uri(tracking_uri)
    print(f"MLflow tracking URI: {tracking_uri}")

    # Use provided experiment name or default
    exp_name = experiment_name or settings.mlflow_experiment_name

    # Create or get experiment
    try:
        experiment = mlflow.get_experiment_by_name(exp_name)
        if experiment is None:
            mlflow.create_experiment(exp_name)
            print(f"Created MLflow experiment: {exp_name}")
        else:
            print(f"Using existing MLflow experiment: {exp_name}")

        mlflow.set_experiment(exp_name)

    except Exception as e:
        print(f"Warning: MLflow setup failed: {e}")


def train_with_mlflow(
    task: str,
    df,
    train_task_fn,
    experiment_name: Optional[str] = None,
    register_model: bool = False,
    auto_promote: bool = False,
    **train_kwargs,
) -> str:
    """Train a model with MLflow tracking and optional model registration."""

    # Get project configuration
    settings = get_settings()
    project_name = settings.project_name

    # Set up MLflow experiment
    setup_mlflow(experiment_name)

    # Create run name with timestamp
    run_name = f"{task}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    # Tags for the run
    tags = {
        "task": task,
        "framework": "scikit-learn",
        "project": "modular-ml-platform",
        "data_source": project_name,
        "automated": "true",
    }

    print(f"Starting MLflow experiment: {experiment_name or 'default'}")
    print(f"Training task: {task}")

    with mlflow.start_run(run_name=run_name, tags=tags) as run:

        try:
            # Log dataset information
            print("Logging dataset information...")
            dataset_info = {
                "dataset_name": f"{project_name}_{task}_dataset",
                "rows": len(df),
                "columns": len(df.columns),
                "memory_usage_mb": df.memory_usage(deep=True).sum() / 1024 / 1024,
                "null_values": df.isnull().sum().sum(),
            }
            mlflow.log_params(dataset_info)

            # Log training parameters
            training_params = {
                "task": task,
                "dataset_size": len(df),
                "feature_count": len(df.columns),
                **train_kwargs,
            }
            mlflow.log_params(training_params)

            # Train the model using dynamic training function
            print("Training model...")
            artifacts_path = train_task_fn(task, df, Path("temp"), **train_kwargs)

            # Load the trained model and metrics
            model_path = artifacts_path / "model.joblib"
            metrics_path = artifacts_path / "metrics.json"

            if not model_path.exists():
                raise FileNotFoundError(f"Model file not found: {model_path}")

            model = joblib.load(model_path)

            # Load and log metrics
            if metrics_path.exists():
                with open(metrics_path, "r") as f:
                    metrics = json.load(f)
                print(f"Logging metrics: {list(metrics.keys())}")
                for key, value in metrics.items():
                    if isinstance(value, (int, float)):
                        mlflow.log_metric(key, float(value))
            else:
                metrics = {}
                print("Warning: No metrics file found")

            # Log the model to MLflow
            model_name = f"{project_name}_{task}"
            print(f"Logging model '{model_name}' to MLflow...")
            mlflow.sklearn.log_model(sk_model=model, artifact_path=model_name)

            # Log additional artifacts if available
            if artifacts_path.exists():
                # Log metrics.json if it exists
                if metrics_path.exists():
                    mlflow.log_artifact(str(metrics_path), "metrics")

                # Log meta.json if it exists
                meta_file = artifacts_path / "meta.json"
                if meta_file.exists():
                    mlflow.log_artifact(str(meta_file), "metadata")
                    
                    # Extract and log feature names as tags for easy API access
                    try:
                        with open(meta_file, "r") as f:
                            metadata = json.load(f)
                        
                        # Log feature names as a tag
                        if "feature_columns" in metadata:
                            feature_names = metadata["feature_columns"]
                            if feature_names:
                                mlflow.set_tag("feature_names", ",".join(feature_names))
                                print(f"Logged {len(feature_names)} feature names to MLflow tags")
                    except Exception as e:
                        print(f"Warning: Could not log feature names: {e}")

            # Get the run ID for model registration
            run_id = run.info.run_id

            # Register model if requested
            if register_model:
                print("Registering model in MLflow registry...")

                model_uri = f"runs:/{run_id}/{model_name}"
                description = f"{project_name.upper()} {task} model trained on {datetime.now().strftime('%Y-%m-%d')}"

                # Register the model
                result = mlflow.register_model(
                    model_uri=model_uri,
                    name=model_name,
                    tags={"framework": "scikit-learn", "project": "dashml-platform"},
                )

                # Update description
                client = mlflow.tracking.MlflowClient()
                client.update_registered_model(name=model_name, description=description)

                version = result.version
                print(f"Registered model '{model_name}' version {version}")

                # Auto-promote to staging
                if auto_promote:
                    print("Auto-promoting model to Staging...")
                    client.transition_model_version_stage(
                        name=model_name, version=version, stage="Staging"
                    )
                    print(
                        "Model promoted to Staging. Use MLflow UI to manually promote to Production when ready."
                    )

            print("Training completed successfully!")
            print(f"MLflow run ID: {run_id}")
            print("Model stored in MLflow only (no local artifacts)")

            # Clean up temporary files
            try:
                import shutil

                if artifacts_path.exists():
                    shutil.rmtree(artifacts_path)
                    print("Cleaned up temporary training files")
            except Exception as e:
                print(f"Warning: Could not clean up temporary files: {e}")

            return run_id

        except Exception as e:
            # Log the error to MLflow
            mlflow.log_params({"error": str(e), "status": "failed"})
            print(f"Error: Training failed: {e}")
            raise


def main():
    # Get project components first to access AVAILABLE_TASKS
    settings = get_settings()
    try:
        load_data_fn, train_task_fn, available_tasks = get_project_components(settings)
    except (ImportError, AttributeError) as e:
        print(f"Error: Could not load project components. {e}")
        sys.exit(1)

    parser = argparse.ArgumentParser(
        description="Train ML models with MLflow tracking",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    parser.add_argument("--task", choices=list(available_tasks.keys()), help="Model to train")
    parser.add_argument("--list", action="store_true", help="List available tasks")
    parser.add_argument(
        "--experiment", type=str, help="MLflow experiment name (default: from settings)"
    )
    parser.add_argument(
        "--register-model",
        action="store_true",
        help="Register the trained model in MLflow registry",
    )
    parser.add_argument(
        "--auto-promote",
        action="store_true",
        help="Automatically promote good models to Staging/Production",
    )
    parser.add_argument("--data-path", type=Path, help="Override default data path")
    parser.add_argument(
        "--nrows",
        type=int,
        default=8000,
        help="Limit number of rows for faster testing (0=all data)",
    )

    args = parser.parse_args()

    if args.list:
        print("Available Training Tasks:")
        print("=" * 50)
        for task, description in available_tasks.items():
            print(f"• {task:<25} - {description}")

        print("\nMLflow Features:")
        print("• --experiment: Custom experiment name")
        print("• --register-model: Register in MLflow model registry")
        print("• --auto-promote: Auto-promote good models to Staging/Production")
        return

    if not args.task:
        print("Error: --task is required (or use --list to see options)")
        sys.exit(1)

    print(f"MLflow Training: {args.task}")

    # Load data
    print("Loading data...")
    data_source = args.data_path or Path(settings.project_data_path)

    if not data_source.exists():
        print(f"Error: Data file not found: {data_source}")
        print("Tip: Set PROJECT_DATA_PATH environment variable or use --data-path")
        print(
            f"Tip: For {settings.project_name} data, set PROJECT_DATA_PATH to your data file path"
        )
        sys.exit(1)

    nrows = None if args.nrows == 0 else args.nrows
    df = load_data_fn(data_source, nrows=nrows)
    print(f"   ✓ Loaded {len(df):,} records")

    # Train with MLflow
    try:
        run_id = train_with_mlflow(
            task=args.task,
            df=df,
            train_task_fn=train_task_fn,
            experiment_name=args.experiment,
            register_model=args.register_model,
            auto_promote=args.auto_promote,
        )

        print("\nTraining completed!")
        print("View results: http://localhost:5000/#/experiments (if MLflow server running)")
        print(f"Run ID: {run_id}")

    except Exception as e:
        print(f"Error: Training failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
