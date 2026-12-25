"""CLI entrypoint for RL-Lab v3 Studio: `python -m studio <serve|worker|service>`."""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m studio",
        description="RL-Lab v3 Studio Control Plane (serve | worker | service)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="Run Studio HTTP API + 6-Tab Web Cockpit")
    p_serve.add_argument("--host", default="0.0.0.0")
    p_serve.add_argument("--port", type=int, default=8192)

    p_worker = sub.add_parser("worker", help="Run GPU Queue Worker daemon")
    p_worker.add_argument("--poll-interval", type=float, default=1.0)

    p_svc = sub.add_parser(
        "service",
        help="Supervise Studio HTTP (8192), TensorBoard (6009), Queue Worker, and code-server (8085)",
    )
    p_svc.add_argument("--host", default="0.0.0.0")
    p_svc.add_argument("--port", type=int, default=8192)
    p_svc.add_argument("--tb-port", type=int, default=6009)
    p_svc.add_argument("--code-host", default="0.0.0.0")
    p_svc.add_argument("--code-port", type=int, default=8085)
    p_svc.add_argument("--vnc-port", type=int, default=8082)
    p_svc.add_argument("--gateway-port", type=int, default=0, help="Enable embedded reverse-proxy gateway on this port (0 = disabled, or set RL_EMBEDDED_GATEWAY=1)")
    p_svc.add_argument("--no-tensorboard", action="store_true")
    p_svc.add_argument("--no-code-server", action="store_true")
    p_svc.add_argument("--no-worker", action="store_true")

    args = parser.parse_args(argv)

    if args.command == "serve":
        from .api import serve

        serve(host=args.host, port=args.port)
        return 0

    if args.command == "worker":
        from .queue_worker import run_worker

        run_worker(poll_interval=args.poll_interval)
        return 0

    if args.command == "service":
        from .service import run_service

        return run_service(
            host=args.host,
            port=args.port,
            tb_port=args.tb_port,
            code_host=args.code_host,
            code_port=args.code_port,
            vnc_port=args.vnc_port,
            gateway_port=args.gateway_port,
            enable_tensorboard=not args.no_tensorboard,
            enable_code_server=not args.no_code_server,
            enable_worker=not args.no_worker,
        )

    return 1


if __name__ == "__main__":
    sys.exit(main())
