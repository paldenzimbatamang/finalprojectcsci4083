"""
Tests for cloud_upload.py, which posts the finished video to Cloudinary.

These use a fake httpx.post, so they're free and work offline.

Run with:  pytest tests/test_cloud_upload.py
"""

import httpx
import pytest

import cloud_upload
import config
from cloud_upload import CloudUploadError, sign, upload_video

URL = "cloudinary://123456:s3cret@my-Cloud"


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "preview_with_voiceover.mp4"
    path.write_bytes(b"mp4 bytes")
    return path


@pytest.fixture
def fake_cloudinary(monkeypatch):
    """Replace httpx.post with one that returns `response` and records the request."""
    monkeypatch.setattr(config, "MOCK_MODE", False)
    monkeypatch.setenv("CLOUDINARY_URL", URL)

    def install(response):
        calls = []

        def fake_post(url, data, files, timeout):
            calls.append({"url": url, "data": data, "file": files["file"].read()})
            return response

        monkeypatch.setattr(httpx, "post", fake_post)
        return calls

    return install


def test_signature_matches_cloudinarys_documented_example():
    # Example from Cloudinary's "Generating authentication signatures" docs.
    params = {"eager": "w_400,h_300,c_pad|w_260,h_200,c_crop", "public_id": "sample_image",
              "timestamp": "1315060510"}

    assert sign(params, "abcd") == "bfd09f95f331f558cbd1320e67aa8d488770583e"


def test_uploads_video_with_signed_request_and_returns_its_link(fake_cloudinary, video):
    calls = fake_cloudinary(httpx.Response(200, json={"secure_url": "https://res.cloudinary.com/x.mp4"}))

    assert upload_video(video, "2026-11-29_101500") == "https://res.cloudinary.com/x.mp4"

    sent = calls[0]
    assert sent["url"] == "https://api.cloudinary.com/v1_1/my-Cloud/video/upload"
    assert sent["file"] == b"mp4 bytes"
    assert sent["data"]["api_key"] == "123456"
    assert sent["data"]["public_id"] == "travel_previews/2026-11-29_101500"
    assert "s3cret" not in sent["data"].values()  # the secret only goes into the signature
    signed = {k: sent["data"][k] for k in ("public_id", "timestamp")}
    assert sent["data"]["signature"] == sign(signed, "s3cret")


def test_skips_upload_when_cloudinary_is_not_set_up(fake_cloudinary, monkeypatch, video):
    calls = fake_cloudinary(None)
    monkeypatch.delenv("CLOUDINARY_URL")

    assert upload_video(video, "run") is None
    assert calls == []


def test_skips_upload_in_mock_mode(fake_cloudinary, monkeypatch, video):
    calls = fake_cloudinary(None)
    monkeypatch.setattr(config, "MOCK_MODE", True)

    assert upload_video(video, "run") is None
    assert calls == []


def test_refused_upload_gives_clear_error_without_the_secret(fake_cloudinary, video):
    fake_cloudinary(httpx.Response(401, json={"error": {"message": "Invalid Signature"}}))

    with pytest.raises(CloudUploadError, match="Invalid Signature") as error:
        upload_video(video, "run")
    assert "s3cret" not in str(error.value)


def test_badly_written_cloudinary_url_gives_clear_error(fake_cloudinary, monkeypatch, video):
    monkeypatch.setenv("CLOUDINARY_URL", "123456:s3cret")

    with pytest.raises(CloudUploadError, match="should look like cloudinary://") as error:
        upload_video(video, "run")
    assert "s3cret" not in str(error.value)


def test_upload_parses_url_without_lowercasing_cloud_name():
    assert cloud_upload._credentials(URL) == ("123456", "s3cret", "my-Cloud")
