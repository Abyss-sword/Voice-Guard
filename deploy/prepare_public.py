"""Build a self-contained Caddy website bundle for the existing ECS adapter."""
from __future__ import annotations

import argparse
import ipaddress
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vguard.run_state import file_sha256, write_json

METHOD = "group_a036_voice_guard"


def public_origin(value):
    if re.search(r"\s", value):
        raise ValueError("origin must not contain whitespace")
    url = urlsplit(value)
    host = url.hostname
    if (url.scheme not in ("http", "https") or not host or url.username or url.password
            or url.path not in ("", "/") or url.query or url.fragment
            or not re.fullmatch(r"[a-zA-Z0-9.-]+", host)):
        raise ValueError("origin must be an HTTP(S) origin, without credentials or a path")
    # Restrict output to an origin that can be used literally in a Caddy site block.
    port = url.port
    if url.scheme == "https":
        try:
            address = ipaddress.ip_address(host)
        except ValueError:
            pass
        else:
            if not address.is_global:
                raise ValueError("Publicly trusted IP certificates require a public IP address")
    return f"{url.scheme}://{host}" + (f":{port}" if port else "")


def caddy_config(origin):
    origin = public_origin(origin)
    tls = ""
    global_options = ""
    url = urlsplit(origin)
    if url.scheme == "https":
        try:
            ipaddress.ip_address(url.hostname)
        except ValueError:
            pass
        else:
            # Clients connecting to an IP commonly omit SNI. The ECS sees its
            # private interface address, so it needs an explicit certificate name.
            global_options = f"{{\n    default_sni {url.hostname}\n}}\n"
            # Caddy defaults to its local CA for IP sites. Explicitly use the
            # public ACME issuer and its IP-capable, automatically renewed profile.
            tls = """    tls {
        issuer acme {
            dir https://acme-v02.api.letsencrypt.org/directory
            profile shortlived
            disable_tlsalpn_challenge
        }
    }
"""
    return f"""# Managed by Voice Guard public deployment
{global_options}{origin} {{
{tls}    encode zstd gzip
    request_body {{
        max_size 62MiB
    }}
    header X-Content-Type-Options nosniff
    handle_path /api/* {{
        reverse_proxy 127.0.0.1:8020 {{
            transport http {{
                response_header_timeout 3600s
                read_timeout 3600s
            }}
        }}
    }}
    handle {{
        root * /var/www/voiceguard/current
        @configuration path / /index.html /methods/*
        header @configuration Cache-Control "no-store"
        file_server
    }}
}}
"""


def stage(dist, output, origin):
    origin = public_origin(origin)
    if not (dist / "index.html").is_file():
        raise ValueError("Build the course frontend before staging")
    output.mkdir(parents=True, exist_ok=False)
    site = output / "site"
    shutil.copytree(dist, site)
    # Existing course links use the old hash route. Redirect only the deployed site.
    index = site / 'index.html'
    html = index.read_text(encoding='utf-8')
    redirect = "<script>if(location.hash==='#/methods/group_xx_voice_guard')location.replace('#/methods/group_a036_voice_guard')</script>"
    index.write_text(html.replace('</head>', redirect + '</head>'), encoding='utf-8')
    manifest = site / "methods" / (METHOD + ".json")
    method = json.loads(manifest.read_text(encoding="utf-8"))
    method["adapter"]["endpoint"] = origin + "/api/process"
    write_json(manifest, method)
    # Only the deployment copy changes; local course submission keeps its own endpoint.
    (output / "Caddyfile").write_text(caddy_config(origin), encoding="utf-8", newline="\n")
    shutil.copyfile(ROOT / "deploy/install_public.sh", output / "install.sh")
    write_json(output / "deployment.json", {
        "origin": origin, "method_id": METHOD,
        "method_url": origin + "/#/methods/" + METHOD,
        "health_url": origin + "/api/health", "public_verified": False,
        "files": {p.relative_to(output).as_posix(): file_sha256(p)
                  for p in sorted(output.rglob("*")) if p.is_file()},
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origin", required=True)
    parser.add_argument("--frontend", type=Path, default=ROOT.parent / "algorithm_research_frontend")
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args()
    origin = public_origin(args.origin)
    frontend = args.frontend.resolve()
    subprocess.run(["node", str(frontend / "node_modules/vite/bin/vite.js"), "build",
                    "--configLoader", "native"], cwd=frontend, check=True)
    stage(frontend / "dist", args.out.resolve(), origin)
    archive = args.out.resolve().with_suffix(".tar.gz")
    if archive.exists():
        raise FileExistsError(archive)
    with tarfile.open(archive, "w:gz") as package:
        for path in sorted(args.out.resolve().iterdir()):
            package.add(path, arcname=path.name)
    print(archive)
    print(file_sha256(archive))


if __name__ == "__main__":
    main()
