"""S3 object store for URI-form runs."""

from __future__ import annotations

import configparser
import logging
import os
import secrets
import time
from pathlib import Path

import boto3
import botocore.config
from boto3.exceptions import S3UploadFailedError
from botocore.exceptions import BotoCoreError, ClientError

from singlomers_web.client import RunFailed
from singlomers_web.settings import Settings


def read_credentials(path: Path | None) -> dict[str, str]:
    """The keys of the [default] profile of an AWS credentials file, as the server reads it."""
    if path is None:
        raise RunFailed(None, "the backend has no S3 credentials file. Start it with --s3-credentials")
    parser = configparser.ConfigParser()
    try:
        with open(path) as file:
            parser.read_file(file)
        section = parser["default"]
        keys = {
            "aws_access_key_id": section["aws_access_key_id"],
            "aws_secret_access_key": section["aws_secret_access_key"],
        }
    except (OSError, KeyError, configparser.Error) as error:
        raise RunFailed(None, f"cannot read the S3 credentials file {path}: {type(error).__name__}") from error
    if section.get("aws_session_token"):
        keys["aws_session_token"] = section["aws_session_token"]
    return keys


class ObjectStore:
    def __init__(self, settings: Settings, *, retry_delay: float = 5.0):
        self.settings = settings
        self.retry_delay = retry_delay

    def client(self):
        config = botocore.config.Config(connect_timeout=30, read_timeout=300, retries={"max_attempts": 3})
        return boto3.client(
            "s3",
            endpoint_url=self.settings.s3_endpoint,
            region_name=self.settings.s3_region,
            config=config,
            **read_credentials(self.settings.s3_credentials),
        )

    def uris(self, run_id: int, task: str) -> tuple[str, str, str]:
        """The key prefix of a run, and its 2 URIs. The random part stops a clash with an earlier database."""
        prefix = f"{self.settings.s3_prefix}/{run_id}-{secrets.token_hex(4)}"
        output = "output.npy" if task == "embedding" else "output.h5ad"
        base = f"s3://{self.settings.s3_bucket}/{prefix}"
        return prefix, f"{base}/request.h5ad", f"{base}/{output}"

    def put(self, path: Path, key: str) -> None:
        client = self.client()
        try:
            client.upload_file(str(path), self.settings.s3_bucket, key)  # multipart above 8 MB
        except (BotoCoreError, ClientError, S3UploadFailedError) as error:
            raise RunFailed(None, f"S3 refused the put of the request body: {error}"[:500]) from error
        finally:
            client.close()

    def get(self, key: str, path: Path) -> None:
        for attempt in range(3):
            client = self.client()
            try:
                client.download_file(self.settings.s3_bucket, key, str(path))
                os.chmod(path, 0o600)
                return
            except (BotoCoreError, ClientError) as error:
                if attempt == 2:
                    raise RunFailed(None, f"S3 refused the get of the output: {error}"[:500]) from error
                time.sleep(self.retry_delay)
            finally:
                client.close()

    def delete(self, prefix: str) -> None:
        """Delete each object below the prefix of a run. An error is logged: the lifecycle rule deletes later."""
        client = self.client()
        try:
            listed = client.list_objects_v2(Bucket=self.settings.s3_bucket, Prefix=prefix + "/").get("Contents", [])
            if listed:
                client.delete_objects(
                    Bucket=self.settings.s3_bucket,
                    Delete={"Objects": [{"Key": o["Key"]} for o in listed]},
                )
        except (BotoCoreError, ClientError) as error:
            logging.getLogger(__name__).warning("the objects of %s stay in the bucket: %s", prefix, error)
        finally:
            client.close()
