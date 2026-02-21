"""
Cloud Storage Handler
Supports: AWS S3, Google Cloud Storage, Azure Blob Storage
Returns a local file path or a presigned URL that OpenCV can read directly.
"""
import os
import logging
import tempfile
from typing import Optional
from urllib.parse import urlparse

logger = logging.getLogger(__name__)


def download_from_s3(s3_uri: str, dest_dir: Optional[str] = None) -> str:
    """
    Download a file from S3.
    Accepts:
      - s3://bucket/key
      - https://bucket.s3.amazonaws.com/key
    Returns local file path.
    """
    try:
        import boto3
        from botocore.exceptions import ClientError
    except ImportError:
        raise ImportError("Run: pip install boto3")

    dest_dir = dest_dir or tempfile.mkdtemp()

    if s3_uri.startswith("s3://"):
        parsed = urlparse(s3_uri)
        bucket = parsed.netloc
        key = parsed.path.lstrip("/")
    else:
        # https://bucket.s3.amazonaws.com/key
        parsed = urlparse(s3_uri)
        parts = parsed.netloc.split(".")
        bucket = parts[0]
        key = parsed.path.lstrip("/")

    filename = os.path.basename(key) or "video.mp4"
    local_path = os.path.join(dest_dir, filename)

    s3 = boto3.client("s3")
    logger.info(f"Downloading s3://{bucket}/{key} → {local_path}")

    try:
        s3.download_file(bucket, key, local_path)
    except ClientError as e:
        raise RuntimeError(f"S3 download failed: {e}")

    return local_path


def get_s3_presigned_url(s3_uri: str, expiry_seconds: int = 3600) -> str:
    """Generate a presigned URL so OpenCV can stream the file directly (no download)."""
    try:
        import boto3
    except ImportError:
        raise ImportError("Run: pip install boto3")

    parsed = urlparse(s3_uri)
    bucket = parsed.netloc
    key = parsed.path.lstrip("/")

    s3 = boto3.client("s3")
    url = s3.generate_presigned_url(
        "get_object",
        Params={"Bucket": bucket, "Key": key},
        ExpiresIn=expiry_seconds,
    )
    return url


def download_from_gcs(gcs_uri: str, dest_dir: Optional[str] = None) -> str:
    """
    Download from Google Cloud Storage.
    Accepts: gs://bucket/object
    """
    try:
        from google.cloud import storage
    except ImportError:
        raise ImportError("Run: pip install google-cloud-storage")

    dest_dir = dest_dir or tempfile.mkdtemp()
    parsed = urlparse(gcs_uri)
    bucket_name = parsed.netloc
    blob_name = parsed.path.lstrip("/")

    filename = os.path.basename(blob_name) or "video.mp4"
    local_path = os.path.join(dest_dir, filename)

    client = storage.Client()
    bucket = client.bucket(bucket_name)
    blob = bucket.blob(blob_name)

    logger.info(f"Downloading {gcs_uri} → {local_path}")
    blob.download_to_filename(local_path)
    return local_path


def download_from_azure(blob_url: str, dest_dir: Optional[str] = None) -> str:
    """
    Download from Azure Blob Storage.
    Accepts: https://<account>.blob.core.windows.net/<container>/<blob>
    Requires AZURE_STORAGE_CONNECTION_STRING or AZURE_SAS_TOKEN env var.
    """
    try:
        from azure.storage.blob import BlobServiceClient
    except ImportError:
        raise ImportError("Run: pip install azure-storage-blob")

    dest_dir = dest_dir or tempfile.mkdtemp()
    conn_str = os.getenv("AZURE_STORAGE_CONNECTION_STRING")
    sas_token = os.getenv("AZURE_SAS_TOKEN")

    parsed = urlparse(blob_url)
    parts = parsed.path.lstrip("/").split("/", 1)
    container_name = parts[0]
    blob_name = parts[1] if len(parts) > 1 else ""

    filename = os.path.basename(blob_name) or "video.mp4"
    local_path = os.path.join(dest_dir, filename)

    if conn_str:
        client = BlobServiceClient.from_connection_string(conn_str)
    elif sas_token:
        account_url = f"https://{parsed.netloc}"
        client = BlobServiceClient(account_url=account_url, credential=sas_token)
    else:
        raise ValueError(
            "Set AZURE_STORAGE_CONNECTION_STRING or AZURE_SAS_TOKEN"
        )

    blob_client = client.get_blob_client(container=container_name, blob=blob_name)
    logger.info(f"Downloading {blob_url} → {local_path}")

    with open(local_path, "wb") as f:
        data = blob_client.download_blob()
        data.readinto(f)

    return local_path


def resolve_video_source(source: str, dest_dir: Optional[str] = None) -> str:
    """
    Given any source string, return a path/URL that OpenCV can open.
    Handles S3, GCS, Azure, HTTP, RTSP, and local files transparently.
    """
    source = source.strip()

    if source.startswith("s3://"):
        # Try presigned URL first (no disk usage), fall back to download
        try:
            return get_s3_presigned_url(source)
        except Exception:
            return download_from_s3(source, dest_dir)

    elif source.startswith("gs://"):
        return download_from_gcs(source, dest_dir)

    elif "blob.core.windows.net" in source:
        return download_from_azure(source, dest_dir)

    # RTSP, HTTP, local file — return as-is
    return source
