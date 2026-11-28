
from pathlib import Path

import research_assistant


def test_research_assistant_package_imports():
    """Verify that the research assistant package imports correctly."""
    package_file = Path(research_assistant.__file__).resolve()

    assert package_file.name == "__init__.py"
    assert package_file.parent.name == "research_assistant"
    assert "src" in package_file.parts
