"""Backend settings and secret transport checks."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

BODY_LIMIT = 256 * 1024 * 1024  # PASS_THROUGH_MAX_BODY_BYTES of Switchyard
LOCAL_HOSTS = ("127.0.0.1", "::1", "localhost")
CLUSTER_SUFFIXES = (".svc", ".svc.cluster.local")


def key_may_go_to(url: str) -> bool:
    """True when a secret can go to `url`: HTTPS, this machine, or a Service name of the cluster."""
    parts = urlsplit(url)
    host = parts.hostname or ""
    return parts.scheme == "https" or host in LOCAL_HOSTS or host.endswith(CLUSTER_SUFFIXES)


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    switchyard_url: str = "http://127.0.0.1:30400"
    key: str | None = None  # INFERENCE_KEY: a key of the Workload
    endpoints: dict[str, str] = field(default_factory=dict)
    spoke_url: str | None = None
    spoke_token: str | None = None  # SPOKE_TOKEN
    spoke_token_file: Path | None = None
    spoke_namespace: str = "cedana-inference"
    s3_bucket: str | None = None
    s3_prefix: str = "runs"
    s3_endpoint: str | None = None
    s3_region: str | None = None
    s3_credentials: Path | None = None
    host: str = "127.0.0.1"
    port: int = 8080
    allowed_hosts: tuple[str, ...] = ("localhost", "127.0.0.1", "[::1]")
    request_timeout: float = 3600.0
    max_upload_bytes: int = 4 * 2**30
    max_uri_bytes: int = 8 * 2**30
    max_data_bytes: int = 50 * 2**30
    # The most stored values of the matrix of 1 Preprocess & QC call. A call at 240,000,000 values had a peak of
    # 8,001 MB; the chart sets the pod limit to 16 GiB with it (designs/qc-and-normalization.org).
    max_preprocess_nnz: int = 240_000_000
    insecure_key: bool = False
    training_s3_prefix: str = "training"
    datasets_s3_prefix: str = "datasets"
    classifiers_s3_prefix: str = "classifiers"
    nfs_host_path: str = "/mnt/cedana-csx"
    datasets_nfs_dir: Path | None = None
    max_concurrent_training: int = 1
    max_gpu_seconds_cap: int = 43200
    preempt_mode: str = "criu"
    default_train_image: str | None = None

    @property
    def training_enabled(self) -> bool:
        return bool(self.spoke_url and self.s3_bucket)

    def read_spoke_token(self) -> str | None:
        """The token of the spoke API. The file is read at each call, so a new token needs no restart."""
        if self.spoke_token_file is not None:
            try:
                return self.spoke_token_file.read_text().strip() or None
            except OSError:
                return None
        return self.spoke_token

    def check(self) -> None:
        urls = {"--switchyard-url": self.switchyard_url}
        urls.update({f"--endpoint {name}": url for name, url in self.endpoints.items()})
        if self.spoke_url:
            urls["--spoke-url"] = self.spoke_url
        for flag, url in urls.items():
            parts = urlsplit(url)
            if parts.scheme not in ("http", "https") or not parts.hostname:
                raise ValueError(f"{flag} must be http:// or https:// with a host, got {url!r}")
        if self.insecure_key:
            return
        if self.key and not key_may_go_to(self.switchyard_url):
            raise ValueError(
                f"INFERENCE_KEY does not go over HTTP to {self.switchyard_url}. Use HTTPS, or set --insecure-key"
            )
        if self.spoke_url and self.read_spoke_token() and not key_may_go_to(self.spoke_url):
            raise ValueError(
                f"the spoke token does not go over HTTP to {self.spoke_url}. Use HTTPS, or set --insecure-key"
            )
