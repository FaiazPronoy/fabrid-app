import base64
import io

import pytest
from PIL import Image

from defects import appearance, camera, motion, summary
from defects.labels import CLASSES


def jpeg(size=(64, 48)) -> str:
    buffer = io.BytesIO()
    Image.new("RGB", size, (120, 40, 40)).save(buffer, format="JPEG")
    return camera.PREFIX + base64.b64encode(buffer.getvalue()).decode()


def test_capture_decodes_to_an_rgb_image():
    image = camera.decode(jpeg())
    assert image.mode == "RGB" and image.size == (64, 48)


@pytest.mark.parametrize(
    ("data", "message"),
    [
        ("", "no picture"),
        ("data:image/png;base64,AAAA", "no picture"),
        (camera.PREFIX + "@@@", "damaged"),
        (camera.PREFIX + base64.b64encode(b"not a jpeg").decode(), "could not be read"),
    ],
)
def test_bad_captures_name_the_problem(data, message):
    with pytest.raises(camera.CaptureError, match=message):
        camera.decode(data)


def test_oversized_capture_is_refused(monkeypatch):
    monkeypatch.setattr(camera, "MAX_BYTES", 10)
    with pytest.raises(camera.CaptureError, match="too large"):
        camera.decode(jpeg())


def test_camera_markup_and_script_agree():
    markup = camera.html()
    for action in ("start", "shoot", "stop", "device"):
        assert f"data-cam='{action}'" in markup
        assert f"action === '{action}'" in camera.SCRIPT or action == "device"
    assert "#fd-shot" in camera.SCRIPT and "enumerateDevices" in camera.SCRIPT
    assert camera.STORAGE_KEY in camera.SCRIPT and "devicechange" in camera.SCRIPT
    assert "isSecureContext" in camera.SCRIPT and "getTracks" in camera.SCRIPT


def test_page_script_wraps_every_part_once():
    script = appearance.page_script(camera.SCRIPT, motion.SCRIPT)
    assert script.startswith("() =>") and script.rstrip().endswith("}")
    assert script.count("window.fdToggleMode = ") == 1
    assert "camStart" in script and "countUp" in script


def test_tiles_keep_counts_of_hidden_classes():
    items = summary.tiles([], classes=[name for name in CLASSES if name != "hole"])
    hole = next(item for item in items if item["name"] == "hole")
    assert hole["off"] and hole["muted"]
    html = summary.tiles_html(items)
    assert "fd-off" in html and "data-class='hole'" in html and "data-count='0'" in html
    assert "show or hide" in html


def test_times_carry_the_display_zone():
    from defects import settings

    stamp = settings.now({"FABRID_APP_TZ": "Asia/Dhaka"})
    assert stamp.endswith("+06:00")
    assert settings.zone_label({"FABRID_APP_TZ": "Asia/Dhaka"}) == "Dhaka time, UTC+6"
    assert settings.zone_name({"FABRID_APP_TZ": "Not/AZone"}) == "UTC"


def test_about_shows_an_example_for_every_class():
    from defects import screens

    html = screens.defect_lines()
    for name in CLASSES:
        assert (screens.CLASS_IMAGES / f"{name.replace(' ', '_')}.jpg").is_file()
        assert f"alt='Labelled example of {name}'" in html
    assert html.count("data:image/jpeg;base64,") == len(CLASSES)
