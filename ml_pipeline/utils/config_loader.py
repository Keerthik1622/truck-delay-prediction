"""
Utility to load config.yaml and environment variables.
Usage:
    from ml_pipeline.utils.config_loader import load_config
    cfg = load_config()
    target = cfg["data"]["target_column"]
"""
import os
import re
import yaml
from dotenv import load_dotenv

load_dotenv()  # loads .env file if present


def _interpolate_env(obj):
    """Recursively replace ${VAR} placeholders with environment variables."""
    if isinstance(obj, str):
        pattern = re.compile(r"\$\{(\w+)\}")
        def replacer(m):
            val = os.getenv(m.group(1))
            if val is None:
                raise EnvironmentError(
                    f"Environment variable '{m.group(1)}' not set. "
                    f"Check your .env file."
                )
            return val
        return pattern.sub(replacer, obj)
    elif isinstance(obj, dict):
        return {k: _interpolate_env(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_interpolate_env(i) for i in obj]
    return obj


def load_config(path: str = "config.yaml") -> dict:
    """Load and return the project config with env vars injected."""
    config_path = os.path.join(os.path.dirname(__file__), "..", "..", path)
    config_path = os.path.abspath(config_path)
    with open(config_path, "r") as f:
        raw = yaml.safe_load(f)
    # Only interpolate the databases section (contains secrets)
    raw["databases"] = _interpolate_env(raw.get("databases", {}))
    return raw
