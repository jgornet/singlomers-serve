"""The process settings for a checkpoint. Each test runs in a new interpreter: the settings are global."""

import subprocess
import sys
import textwrap


def run(code: str, env=None) -> str:
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)], check=True, capture_output=True, text=True, env=env
    ).stdout.strip()


def test_prepare_process_sets_the_environment_before_torch():
    output = run(
        """
        import os
        from singlomers_serve.process import prepare_process, apply_torch_threads
        threads = prepare_process(3)
        import torch
        apply_torch_threads(threads)
        print(os.environ["OMP_NUM_THREADS"], os.environ["HF_HUB_OFFLINE"], torch.get_num_threads(),
              torch.get_num_interop_threads())
        """
    )
    assert output == "3 1 3 1"


def test_the_thread_count_defaults_to_the_cpu_limit():
    output = run(
        """
        from singlomers_serve.process import cpu_limit, prepare_process
        print(prepare_process() == cpu_limit() >= 1)
        """
    )
    assert output == "True"


def test_the_pipelines_get_no_worker_processes(model_dir):
    output = run(
        f"""
        import torch.utils.data as data
        calls = []
        original = data.DataLoader.__init__
        def spy(self, *args, **kwargs):
            calls.append(kwargs.get("num_workers", 0))
            original(self, *args, **kwargs)
        data.DataLoader.__init__ = spy
        from singlomers_serve.server import Server
        Server.load({str(model_dir)!r}, ["embedding", "simulation"], "cpu").warm_up()
        print(calls and set(calls) == {{0}})
        """
    )
    assert output == "True"
