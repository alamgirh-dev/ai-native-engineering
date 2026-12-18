from pathlib import Path

import ai_evaluation_reliability_observability as package


def test_package_import_resolves_to_project_source() -> None:
    project_root = Path(__file__).resolve().parents[1]

    expected_path = project_root / "src" / "ai_evaluation_reliability_observability" / "__init__.py"

    actual_path = Path(package.__file__).resolve()

    assert actual_path == expected_path.resolve()
