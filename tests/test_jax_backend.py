"""T4. T3 runs in test_app.py and test_uri.py."""

import os
import subprocess
import sys

import pytest


def test_no_tpu_exits_with_status_1_and_a_message(model_dir):
    pytest.importorskip("jax")
    command = [sys.executable, "-m", "singlomers_serve.cli", "--model", str(model_dir), "--backend", "jax"]
    result = subprocess.run(command, env={**os.environ, "JAX_PLATFORMS": "tpu"}, capture_output=True, timeout=300)
    assert result.returncode == 1
    assert b"JAX has no device for JAX_PLATFORMS='tpu'" in result.stderr
