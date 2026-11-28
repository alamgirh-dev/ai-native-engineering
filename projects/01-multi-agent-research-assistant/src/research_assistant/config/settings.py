from dotenv import load_dotenv

# Load environment variables from the project root .env file.
load_dotenv()


def get_required_env(name: str) -> str:
    """Return a required environment variable."""
    import os

    value = os.getenv(name)

    if not value or not value.strip():
        raise ValueError(f"Required environment variable is missing: {name}")

    return value.strip()