"""
cloud_upload.py - posts the finished video to Cloudinary so it has a shareable link.

This is plain Python, not an agent: it makes no decisions.

Setup: put CLOUDINARY_URL in .env. Cloudinary's dashboard shows it as the
"API environment variable": cloudinary://API_KEY:API_SECRET@CLOUD_NAME
Without it (or in mock mode) the upload is skipped and the video stays local.

WHY no cloudinary library: one signed POST is about 15 lines with httpx
(already installed) and hashlib.
"""

import hashlib
import os
import time
from pathlib import Path
from urllib.parse import urlparse

import config

UPLOAD_URL = "https://api.cloudinary.com/v1_1/{cloud}/video/upload"
FOLDER = "travel_previews"
TIMEOUT_SECONDS = 120


class CloudUploadError(Exception):
    """A problem uploading to Cloudinary, in plain English (never includes the secret)."""


def upload_video(path: Path, name: str) -> str | None:
    """
    Upload the video at `path` as travel_previews/<name> and return its https link.
    Returns None (no upload) in mock mode or when CLOUDINARY_URL isn't set.
    """
    setting = os.environ.get("CLOUDINARY_URL", "").strip()
    if config.MOCK_MODE or not setting:
        return None
    import httpx  # imported here so mock mode never needs it

    api_key, secret, cloud = _credentials(setting)
    params = {"public_id": f"{FOLDER}/{name}", "timestamp": str(int(time.time()))}
    data = {**params, "api_key": api_key, "signature": sign(params, secret)}
    try:
        with path.open("rb") as file:
            response = httpx.post(UPLOAD_URL.format(cloud=cloud), data=data,
                                  files={"file": file}, timeout=TIMEOUT_SECONDS)
    except httpx.HTTPError as error:
        raise CloudUploadError(f"Couldn't reach Cloudinary ({error}). Check your internet connection.") from error
    if response.status_code >= 400:
        raise CloudUploadError(f"Cloudinary refused the upload (error {response.status_code}): "
                               f"{_error_message(response)}")
    try:
        url = response.json()["secure_url"]
    except (ValueError, KeyError, TypeError) as error:
        raise CloudUploadError("Cloudinary's answer had no video link.") from error
    if not isinstance(url, str) or not url.startswith("https://"):  # it goes into a link on our page
        raise CloudUploadError("Cloudinary's answer had no https video link.")
    return url


def sign(params: dict, secret: str) -> str:
    """Cloudinary's signature: SHA-1 of the sorted "key=value&..." params followed by the secret."""
    text = "&".join(f"{key}={params[key]}" for key in sorted(params))
    return hashlib.sha1((text + secret).encode()).hexdigest()


def _credentials(setting: str) -> tuple[str, str, str]:
    """cloudinary://KEY:SECRET@CLOUD -> (key, secret, cloud). netloc keeps the cloud name's case."""
    parsed = urlparse(setting)
    login, _, cloud = parsed.netloc.rpartition("@")
    api_key, _, secret = login.partition(":")
    if parsed.scheme != "cloudinary" or not (api_key and secret and cloud):
        raise CloudUploadError("CLOUDINARY_URL should look like cloudinary://API_KEY:API_SECRET@CLOUD_NAME "
                               "(copy it from the Cloudinary dashboard).")
    return api_key, secret, cloud


def _error_message(response) -> str:
    """Cloudinary's own explanation, e.g. "Invalid Signature"."""
    try:
        return response.json()["error"]["message"]
    except (ValueError, KeyError, TypeError):
        return response.text[:200]
