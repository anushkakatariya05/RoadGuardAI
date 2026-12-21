from pathlib import Path
from streamlit.testing.v1 import AppTest


APP_PATH = Path(__file__).resolve().parent.parent / "app.py"

MAIN_MENU = [
    "Home",
    "Inspect Road",
    "Report a Road Issue",
    "Road Map & Routes",
    "Records & Reports",
    "About & Help",
]


def test_main_navigation_renders_without_exceptions():
    for option in MAIN_MENU:
        app = AppTest.from_file(APP_PATH, default_timeout=60).run()

        assert not app.exception, f"Initial load failed: {app.exception}"
        assert len(app.radio) >= 1

        app.radio[0].set_value(option)
        app.run(timeout=60)

        assert not app.exception, (
            f"Navigation failed for {option}: {app.exception}"
        )


def test_secondary_navigation_renders_without_exceptions():
    sections = {
        "Inspect Road": ("inspection_mode", [
            "Image Detection",
            "Video Analysis",
        ]),
        "Road Map & Routes": ("road_map_section", [
            "Road Risk Map",
            "Route Survey",
            "Route Checker",
        ]),
        "Records & Reports": ("records_section", [
            "Detection History",
            "Analytics",
            "Reports & Downloads",
        ]),
    }

    for main_option, (widget_key, sub_options) in sections.items():
        for sub_option in sub_options:
            app = AppTest.from_file(APP_PATH, default_timeout=60).run()

            app.radio[0].set_value(main_option)
            app.run(timeout=60)

            assert not app.exception, (
                f"Main navigation failed for {main_option}: {app.exception}"
            )

            secondary_radio = next(
                radio for radio in app.radio
                if radio.key == widget_key
            )

            secondary_radio.set_value(sub_option)
            app.run(timeout=60)

            assert not app.exception, (
                f"Page failed for {sub_option}: {app.exception}"
            )
