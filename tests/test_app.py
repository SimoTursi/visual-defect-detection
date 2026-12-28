"""Use the app like a visitor, without a browser. A fake model keeps these tests fast."""

import io

import pytest
from PIL import Image
from streamlit.testing.v1 import AppTest

import src.inspector
from src.config import ROOT
from src.inspector import Inspection, load_settings, make_square


class FakeInspector:
    ratio = 1.5

    def inspect(self, image, category, settings):
        photo, cropped = make_square(image)
        return Inspection(self.ratio, photo, photo, cropped)


class EmptyInspector:
    def inspect(self, image, category, settings):
        raise FileNotFoundError


def open_app(monkeypatch, inspector=FakeInspector):
    import streamlit as st

    st.cache_resource.clear()  # otherwise the previous test's model would be reused
    monkeypatch.setattr(src.inspector, "Inspector", inspector)
    app = AppTest.from_file(str(ROOT / "app" / "app.py"), default_timeout=30).run()
    assert not app.exception
    return app


def page(app) -> str:
    """All the text on the page, HTML blocks included."""
    return " ".join(str(getattr(item, "value", "")) + str(item.proto) for item in app.main)


def upload(app, size=(40, 40), content=None):
    if content is None:
        buffer = io.BytesIO()
        Image.new("RGB", size).save(buffer, "PNG")
        content = buffer.getvalue()
    app.file_uploader[0].upload("photo.png", content, "image/png")
    app.run()
    assert not app.exception
    return app


@pytest.mark.parametrize(
    ("ratio", "verdict", "score", "side"),
    [
        (1.5, "Check this part", "150", "above"),
        (0.9, "This part passes", "90", "below"),
        (1.0004, "Check this part", "100.1", "above"),
        (0.9996, "This part passes", "99.9", "below"),
        (1.0, "This part passes", "100", "below"),
    ],
)
def test_verdict(monkeypatch, ratio, verdict, score, side):
    monkeypatch.setattr(FakeInspector, "ratio", ratio)
    text = page(open_app(monkeypatch))
    assert verdict in text and f"<b>{score}</b>" in text
    assert f"This part: {score}<" in text and f"part is {side} the alarm level" in text


def test_chart_has_one_dot_per_known_part(monkeypatch):
    settings = load_settings("bottle")
    text = page(open_app(monkeypatch))
    for kind, parts in (("good", settings.good_ratios), ("defective", settings.defective_ratios)):
        # The page text holds each block twice: once as value, once as raw content.
        assert text.count(f"dot {kind}") in (len(parts), 2 * len(parts))


def test_every_example_opens_with_its_real_results(monkeypatch):
    app = open_app(monkeypatch)
    seen = 0
    expected = {"bottle": ["100%", "10%"], "pill": ["95%", "15%"], "capsule": ["93%", "17%"]}
    for product, percentages in expected.items():
        app.radio(key="product").set_value(product).run()
        assert [metric.value for metric in app.metric] == percentages
        for name in app.radio(key=f"example_{product}").options:
            app.radio(key=f"example_{product}").set_value(name).run()
            assert not app.exception
            assert "really is" in page(app)
            seen += 1
    assert seen == 7


def test_upload_replaces_the_example(monkeypatch):
    app = upload(open_app(monkeypatch))
    assert "really is" not in page(app)
    assert not app.info
    assert "not square" in upload(app, size=(60, 40)).info[0].value


def test_problems_are_explained(monkeypatch):
    assert "cannot be read" in upload(open_app(monkeypatch), content=b"not a photo").error[0].value
    assert "make patchcore" in open_app(monkeypatch, EmptyInspector).error[0].value
    monkeypatch.setattr(FakeInspector, "ratio", 4)
    assert "very different" in open_app(monkeypatch).warning[0].value
