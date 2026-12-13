"""通过本地 HTTP 服务发布静态看板和实验数据。"""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from .compare import compare_rows
from .data import Roots, discover_runs as discover_runs, run_paths

STATIC = Path(__file__).with_name("static")
TYPES = {
    "index.html": "text/html", "app.js": "text/javascript",
    "compare.js": "text/javascript", "styles.css": "text/css",
}


def live_page() -> str:
    """读取实时页面模板。"""
    return (STATIC / "index.html").read_text("utf8")


def make_handler(models_dir: Roots) -> type[BaseHTTPRequestHandler]:
    """将请求限定到指定实验目录和固定资源清单。"""

    class DashboardHandler(BaseHTTPRequestHandler):
        """处理只读请求。"""

        def send_body(self, body: bytes, mime: str, status: int = 200) -> None:
            """按字节长度发送内容，避免浏览器复用旧数据。"""
            self.send_response(status)
            self.send_header("Content-Type", f"{mime}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def send_json(self, data: object, status: int = 200) -> None:
            """发送标准 JSON。"""
            self.send_body(json.dumps(data, allow_nan=False).encode(), "application/json", status)

        def do_GET(self) -> None:
            """按已发现的实验名查询，避免用请求参数拼接文件路径。"""
            path = urlsplit(self.path).path
            if path == "/":
                self.send_body(live_page().encode(), "text/html")
                return
            if path.startswith("/static/"):
                name = path.removeprefix("/static/")
                if name in TYPES:
                    self.send_body((STATIC / name).read_bytes(), TYPES[name])
                    return
            if path == "/api/runs":
                self.send_json([summary for summary, _ in discover_runs(models_dir, summary_only=True)])
                return
            if path == "/api/compare":
                rows = [
                    row for label, directory in run_paths(models_dir).items()
                    if directory.is_dir()
                    for row in compare_rows(directory, label)
                ]
                self.send_json({"rows": rows})
                return
            if path.startswith("/api/runs/"):
                tag = unquote(path.removeprefix("/api/runs/"))
                if (tag.count("/") > 1 or any(part in ("", ".", "..") for part in tag.split("/"))
                        or any(c in tag for c in "\\:\0")):
                    self.send_json({"error": "Invalid run id"}, 400)
                    return
                for summary, data in discover_runs(models_dir, tag):
                    self.send_json({**data, **summary})
                    return
            self.send_json({"error": "Not found"}, 404)

    return DashboardHandler


def main() -> None:
    """启动单线程服务，按 Ctrl+C 结束。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--models-dir", "--runs-dir", type=Path, action="extend", nargs="+")
    args = parser.parse_args()
    with HTTPServer((args.host, args.port), make_handler(args.models_dir or Path("output/ml-models"))) as server:
        print(f"http://{args.host}:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
