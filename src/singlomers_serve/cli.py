"""`singlomers-serve`: load 1 model, run 1 warm-up pass, then serve HTTP."""

import argparse
import logging
import time

from .process import apply_torch_threads, prepare_process

logger = logging.getLogger("singlomers_serve")


def parse(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="singlomers-serve", description=__doc__)
    parser.add_argument("--model", required=True, help="Directory of a saved singlomers model.")
    parser.add_argument("--model-id", help="The id in GET /v1/models. Defaults to the name of the directory.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--tasks", default="embedding,simulation,classification", help="Comma-separated tasks.")
    parser.add_argument("--classifier", help="A skops file of a tissue classifier. Classification needs it.")
    parser.add_argument("--device", help="Defaults to cuda:0 when there is a GPU, else cpu.")
    parser.add_argument("--threads", type=int, help="CPU threads. Defaults to the CPU limit of the container.")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse(argv)
    # Before torch is imported: OpenMP reads the thread count 1 time.
    threads = prepare_process(args.threads)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    import torch
    import uvicorn

    from .app import create_app
    from .server import Server

    apply_torch_threads(threads)
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    tasks = [task for task in args.tasks.split(",") if task]

    start = time.perf_counter()
    server = Server.load(args.model, tasks, device, args.model_id, args.classifier)
    loaded = time.perf_counter()
    server.warm_up()
    if device.startswith("cuda"):
        torch.cuda.synchronize()
        # The warm-up of 512 cells leaves about 15 GB in the allocator cache of the cifm-v1-100m model. A mint
        # copies all of it. The CUDA context and the library handles stay, and they are the slow part.
        torch.cuda.empty_cache()
    logger.info(
        "model %s on %s, tasks %s, %d threads: load %.1f s, warm-up %.1f s",
        server.model_id,
        device,
        sorted(server.pipelines),
        threads,
        loaded - start,
        time.perf_counter() - loaded,
    )
    # 1 process, no reload: there is 1 process to dump.
    uvicorn.run(create_app(server), host=args.host, port=args.port, workers=1, access_log=False)


if __name__ == "__main__":
    main()
