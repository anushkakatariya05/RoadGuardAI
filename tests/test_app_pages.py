import pytest
from pathlib import Path
from streamlit.testing.v1 import AppTest


PAGES = [
    "Dashboard",
    "Route Survey",
    "Route Checker",
    "Image Detection",
    "Video Analysis",
    "Risk Map",
    "History",
    "Analytics",
    "Reports",
    "About & Help",
]


@pytest.mark.parametrize("page_name", PAGES)
def test_app_page_renders_without_exceptions(page_name):
    app = AppTest.from_file(Path(__file__).resolve().parent.parent / "app.py", default_timeout=30).run()

    assert app.exception == [], app.exception
    assert len(app.radio) >= 1

    app.radio[0].set_value(page_name)
    app.run()

    assert app.exception == [], app.exception
