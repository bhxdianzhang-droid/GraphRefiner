from __future__ import annotations

import argparse
import json
import os
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any, Dict

import torch

from . import __version__
from .llm_client import LLMClient


def _cmd_check(skip_api: bool) -> int:
    info: Dict[str, Any] = {
        "package": "graphrefiner",
        "version": __version__,
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "api_configured": bool(os.getenv("DEEPSEEK_API_KEY", "").strip()),
        "api_model": os.getenv("DEEPSEEK_MODEL", "deepseek-flash"),
    }
    if not skip_api and info["api_configured"]:
        cli = LLMClient()
        reply = cli.complete("Reply OK", system_prompt="Reply OK only.", max_tokens=8)
        info["api_probe"] = "ok" if reply else "empty"
    print(json.dumps(info, indent=2))
    return 0


def _cmd_serve(host: str, port: int) -> int:
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send(
                    200,
                    {
                        "status": "ok",
                        "service": "graphrefiner",
                        "version": __version__,
                        "cuda_available": torch.cuda.is_available(),
                    },
                )
            else:
                self._send(404, {"error": "not_found"})

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = HTTPServer((host, port), Handler)
    print(f"GraphRefiner service listening on http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="graphrefiner")
    sub = parser.add_subparsers(dest="command", required=True)

    p_chk = sub.add_parser("check")
    p_chk.add_argument("--skip-api", action="store_true")

    p_srv = sub.add_parser("serve")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()
    if args.command == "check":
        raise SystemExit(_cmd_check(args.skip_api))
    if args.command == "serve":
        raise SystemExit(_cmd_serve(args.host, args.port))


if __name__ == "__main__":
    main()
