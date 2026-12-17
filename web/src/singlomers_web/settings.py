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
    # The most cells of the joint UMAP and Leiden of an embedding batch: above it they use a landmark set. The most
    # labeled cells of a CPU classifier-fit from an embedding batch. Measurement, Results of designs/batch-inference.org
    # gives the memory of each at these values.
    max_batch_embedding_cells: int = 1_000_000
    max_cpu_fit_cells: int = 500_000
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
    public_url: str | None = None
    session_secret: str | None = None
    mcp_key: str | None = None  # MCP_KEY: the shared secret of singlomers-mcp. None: no call of it is accepted.
    google_client_id: str | None = None
    google_client_secret: str | None = None
    github_client_id: str | None = None
    github_client_secret: str | None = None
    admin_emails: tuple[str, ...] = ()
    admin_github_logins: tuple[str, ...] = ()
    revoked_users: tuple[str, ...] = ()
    require_auth: bool = False

    @property
    def training_enabled(self) -> bool:
        return bool(self.spoke_url and self.s3_bucket)

    @property
    def google_enabled(self) -> bool:
        return bool(self.google_client_id and self.google_client_secret)

    @property
    def github_enabled(self) -> bool:
        return bool(self.github_client_id and self.github_client_secret)

    @property
    def oauth_providers(self) -> tuple[str, ...]:
        out: list[str] = []
        if self.google_enabled:
            out.append("google")
        if self.github_enabled:
            out.append("github")
        return tuple(out)

    @property
    def auth_enabled(self) -> bool:
        return bool(self.require_auth or self.oauth_providers)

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
        if self.public_url:
            urls["--public-url"] = self.public_url
        for flag, url in urls.items():
            parts = urlsplit(url)
            if parts.scheme not in ("http", "https") or not parts.hostname:
                raise ValueError(f"{flag} must be http:// or https:// with a host, got {url!r}")
        if bool(self.google_client_id) != bool(self.google_client_secret):
            raise ValueError("GOOGLE_CLIENT_ID and GOOGLE_CLIENT_SECRET must be set together")
        if bool(self.github_client_id) != bool(self.github_client_secret):
            raise ValueError("GITHUB_CLIENT_ID and GITHUB_CLIENT_SECRET must be set together")
        if self.auth_enabled:
            if not self.oauth_providers:
                raise ValueError("OAuth is required (--require-auth), so configure Google and/or GitHub OAuth")
            if not self.session_secret or len(self.session_secret) < 32:
                raise ValueError("SESSION_SECRET must be at least 32 characters when OAuth is enabled")
            if self.public_url and not self.insecure_key and not key_may_go_to(self.public_url):
                raise ValueError(f"--public-url must use HTTPS outside localhost, got {self.public_url!r}")
        if self.mcp_key is not None and len(self.mcp_key) < 32:
            raise ValueError("MCP_KEY must have 32 characters or more")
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
