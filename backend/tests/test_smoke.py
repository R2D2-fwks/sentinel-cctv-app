"""Smoke tests — verify basic project structure and imports."""
import sys
import os


def test_python_version():
    """Python 3.10+ is required."""
    assert sys.version_info >= (3, 10)


def test_backend_files_exist():
    """Core backend modules are present."""
    backend = os.path.join(os.path.dirname(__file__), "..")
    expected = ["main.py", "config.py", "detector.py",
                "action_recognizer.py", "stream_handler.py",
                "pipeline.py", "alert_manager.py", "cloud_handler.py"]
    for fname in expected:
        assert os.path.isfile(os.path.join(backend, fname)), f"Missing: {fname}"


def test_env_example_exists():
    """Project ships with a .env.example template."""
    root = os.path.join(os.path.dirname(__file__), "..", "..", )
    assert os.path.isfile(os.path.join(root, ".env.example"))
