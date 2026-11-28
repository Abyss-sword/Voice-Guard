"""Exercise real Caddy routing with an isolated test backend; no model inference."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urljoin
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from deploy.prepare_public import METHOD, stage
from vguard.run_state import write_json


class Backend(BaseHTTPRequestHandler):
    sample = (ROOT / "platform/samples" / METHOD / "input.wav").read_bytes()
    uploaded = False

    def log_message(self, *_args):
        pass

    def do_GET(self):
        if self.path == "/health":
            data, content_type = b'{"status":"ok"}', "application/json"
        elif self.path == "/files/job/defended.wav":
            data, content_type = self.sample, "audio/wav"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        data = self.rfile.read(int(self.headers["Content-Length"]))
        Backend.uploaded = self.path == "/process" and self.sample in data and b"multipart/form-data" in self.headers["Content-Type"].encode()
        response = json.dumps({"artifacts": [{"kind": "audio", "url": "./files/job/defended.wav"}]}).encode()
        self.send_response(200 if Backend.uploaded else 400)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(response)))
        self.end_headers()
        self.wfile.write(response)


def run(caddy, frontend):
    backend = ThreadingHTTPServer(("127.0.0.1", 0), Backend)
    thread = threading.Thread(target=backend.serve_forever, daemon=True)
    thread.start()
    with socket.socket() as port:
        port.bind(("127.0.0.1", 0))
        web_port = port.getsockname()[1]
    origin = f"http://127.0.0.1:{web_port}"
    try:
        with tempfile.TemporaryDirectory(prefix="voiceguard-proxy-") as temporary:
            bundle = Path(temporary) / "bundle"
            stage(frontend, bundle, origin)
            config = bundle / "Caddyfile"
            text = config.read_text().replace("127.0.0.1:8020", f"127.0.0.1:{backend.server_port}")
            text = text.replace("/var/www/voiceguard/current", json.dumps(str(bundle / "site")))
            config.write_text("{\n admin off\n}\n" + text)
            with (bundle / "caddy.log").open("w") as log:
                process = subprocess.Popen([str(caddy), "run", "--config", str(config), "--adapter", "caddyfile"], stdout=log, stderr=log)
                try:
                    for _ in range(100):
                        try:
                            with urlopen(origin + "/", timeout=1) as response:
                                assert b'id="root"' in response.read()
                            break
                        except URLError:
                            if process.poll() is not None:
                                raise RuntimeError((bundle / "caddy.log").read_text())
                            time.sleep(.05)
                    else:
                        raise RuntimeError("Caddy startup timed out")
                    with urlopen(origin + "/api/health") as response:
                        assert json.load(response)["status"] == "ok"
                    with urlopen(origin + f"/methods/{METHOD}.json") as response:
                        method = json.load(response)
                        assert response.headers["Cache-Control"] == "no-store"
                    endpoint = method["adapter"]["endpoint"]
                    boundary = "voiceguard-proxy-test"
                    body = (f'--{boundary}\r\nContent-Disposition: form-data; name="defend_audio"; filename="sample.wav"\r\n'
                            'Content-Type: audio/wav\r\n\r\n').encode() + Backend.sample + f'\r\n--{boundary}--\r\n'.encode()
                    with urlopen(Request(endpoint, body, {"Content-Type": f"multipart/form-data; boundary={boundary}"})) as response:
                        artifact = json.load(response)["artifacts"][0]
                    with urlopen(urljoin(endpoint, artifact["url"])) as response:
                        assert response.read() == Backend.sample
                    sample = f"/samples/{METHOD}/input.wav"
                    with urlopen(Request(origin + sample, headers={"Range": "bytes=0-43"})) as response:
                        assert response.status == 206 and response.read() == Backend.sample[:44]
                    try:
                        urlopen(origin + "/deploy/install_public.sh")
                    except HTTPError as error:
                        assert error.code == 404
                    else:
                        raise AssertionError("Source files are publicly served")
                    return {"test_backend_only": True, "homepage": True, "manifest": True, "health_proxy": True,
                            "multipart_forwarding": True, "relative_download": True, "audio_range": True,
                            "source_outside_web_root": True}
                finally:
                    process.terminate()
                    process.wait(timeout=15)
    finally:
        backend.shutdown()
        backend.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--caddy", type=Path, required=True)
    parser.add_argument("--dist", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = run(args.caddy.resolve(), args.dist.resolve())
    write_json(args.out, result)
    print(json.dumps(result, indent=2))
