"""The URI form: read the input tissue from S3 and write the output to S3.

Each request reads the credentials file and builds a new S3 client, then closes it. A mint taken between
requests then holds no open connection and no client with a key. A key rotation needs no new mint.
"""

import configparser
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from .server import TaskError

DEFAULT_MAX_URI_BYTES = 8 * 2**30


@dataclass
class S3Settings:
    credentials_file: Path | None = None
    endpoint_url: str | None = None
    region: str | None = None
    max_bytes: int = DEFAULT_MAX_URI_BYTES


def split_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3":
        raise TaskError(400, f"{uri!r}: the URI form reads and writes s3:// URIs only")
    if not parsed.netloc or not parsed.path.strip("/"):
        raise TaskError(400, f"{uri!r}: an s3:// URI needs a bucket and a key")
    return parsed.netloc, parsed.path.lstrip("/")


def read_credentials(path: Path | None) -> dict:
    """The keys of the `[default]` profile of an AWS credentials file."""
    if path is None:
        raise TaskError(500, "the server has no S3 credentials file. Start it with --s3-credentials")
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
        raise TaskError(500, f"cannot read the S3 credentials file {path}: {error}") from error
    if section.get("aws_session_token"):
        keys["aws_session_token"] = section["aws_session_token"]
    return keys


class S3Session:
    """1 S3 client for 1 request. Use it as a context manager: the client closes at the end."""

    def __init__(self, settings: S3Settings):
        self.settings = settings
        self.client = None

    def __enter__(self) -> "S3Session":
        import boto3

        self.client = boto3.client(
            "s3",
            endpoint_url=self.settings.endpoint_url,
            region_name=self.settings.region,
            **read_credentials(self.settings.credentials_file),
        )
        return self

    def __exit__(self, *exc) -> None:
        self.client.close()
        self.client = None

    def read(self, uri: str) -> bytes:
        bucket, key = split_uri(uri)
        with _s3_errors(uri):
            size = self.client.head_object(Bucket=bucket, Key=key)["ContentLength"]
            if size > self.settings.max_bytes:
                raise TaskError(413, f"{uri} has {size} bytes. The limit is {self.settings.max_bytes} bytes")
            return self.client.get_object(Bucket=bucket, Key=key)["Body"].read()

    def write(self, uri: str, data: bytes, media_type: str) -> None:
        bucket, key = split_uri(uri)
        with _s3_errors(uri):
            self.client.put_object(Bucket=bucket, Key=key, Body=data, ContentType=media_type)

    def delete_prefix(self, uri: str) -> int:
        """Delete every object under an s3://bucket/prefix/ URI. Returns deleted count."""
        bucket, prefix = split_uri(uri)
        prefix = prefix.rstrip("/") + "/"
        deleted = 0
        with _s3_errors(uri):
            paginator = self.client.get_paginator("list_objects_v2")
            for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
                keys = [{"Key": obj["Key"]} for obj in page.get("Contents", [])]
                if keys:
                    self.client.delete_objects(Bucket=bucket, Delete={"Objects": keys})
                    deleted += len(keys)
        return deleted


class _s3_errors:
    """Turn an S3 error into a 502 with the status and the error code of S3."""

    def __init__(self, uri: str):
        self.uri = uri

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        from botocore.exceptions import BotoCoreError, ClientError

        if isinstance(error, ClientError):
            status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            code = error.response.get("Error", {}).get("Code")
            raise TaskError(502, f"S3 refused {self.uri}: status {status}, code {code}") from error
        if isinstance(error, BotoCoreError):
            raise TaskError(502, f"S3 failed for {self.uri}: {error}") from error
        return False


def run_uri(server, task: str, payload, arguments: dict, settings: S3Settings):
    """Run a task on the tissue at `input_uri`. Embedding and simulation write to `output_uri`."""
    import json

    from .server import Result

    if not isinstance(payload, dict) or not isinstance(payload.get("input_uri"), str):
        raise TaskError(400, 'the JSON body needs "input_uri": "s3://bucket/key"')
    output_uri = payload.get("output_uri")
    if task != "classification":
        if not isinstance(output_uri, str):
            raise TaskError(400, f'the task {task} needs "output_uri": "s3://bucket/key"')
        split_uri(output_uri)
    with S3Session(settings) as s3:
        result = server.run(task, s3.read(payload["input_uri"]), arguments)
        if task == "classification":
            return result
        s3.write(output_uri, result.body, result.media_type)
    body = json.dumps({"output_uri": output_uri, "cells": result.cells}).encode()
    return Result(body, "application/json", result.cells)
