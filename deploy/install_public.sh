#!/usr/bin/env bash
# Run from the unpacked website bundle, as root, on the existing GPU ECS.
set -euo pipefail
bundle_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
project_dir="${1:-/root/voiceguard}"
if [[ "$EUID" -ne 0 ]]; then
    echo 'Run with sudo or as root.' >&2
    exit 1
fi
test -x "$project_dir/.venv/bin/python"
test -f "$bundle_dir/site/index.html"
test -f "$bundle_dir/Caddyfile"
"$project_dir/.venv/bin/python" - "$bundle_dir" <<'PY'
import hashlib, json, pathlib, sys
root = pathlib.Path(sys.argv[1]).resolve()
manifest = json.loads((root / 'deployment.json').read_text())
for name, digest in manifest['files'].items():
    path = (root / name).resolve()
    if root not in path.parents or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise SystemExit(f'Bundle verification failed: {name}')
PY
curl --fail --silent --show-error http://127.0.0.1:8020/health | "$project_dir/.venv/bin/python" -c \
    'import json,sys; assert json.load(sys.stdin)["status"] == "ok", "Start voiceguard-platform first"'

installed_now=false
if ! command -v caddy >/dev/null; then
    apt-get update
    if ! apt-cache show caddy >/dev/null 2>&1; then
        apt-get install -y debian-keyring debian-archive-keyring apt-transport-https curl gnupg
        curl --fail --silent --show-error --location https://dl.cloudsmith.io/public/caddy/stable/gpg.key \
            | gpg --dearmor --batch --yes -o /usr/share/keyrings/caddy-stable-archive-keyring.gpg
        curl --fail --silent --show-error --location https://dl.cloudsmith.io/public/caddy/stable/debian.deb.txt \
            -o /etc/apt/sources.list.d/caddy-stable.list
        chmod 644 /usr/share/keyrings/caddy-stable-archive-keyring.gpg /etc/apt/sources.list.d/caddy-stable.list
        apt-get update
    fi
    apt-get install -y caddy
    installed_now=true
fi
if [[ -f /etc/caddy/Caddyfile ]] && ! "$installed_now" && \
   ! grep -q '^# Managed by Voice Guard public deployment' /etc/caddy/Caddyfile; then
    echo 'Existing Caddy configuration found; integrate this bundle manually to preserve other sites.' >&2
    exit 1
fi

release="$(date -u +%Y%m%dT%H%M%SZ)-$$"
web_root=/var/www/voiceguard
release_dir="$web_root/releases/$release"
mkdir -p "$release_dir" /etc/caddy
cp -a "$bundle_dir/site/." "$release_dir/"
if [[ -d "$web_root/current/downloads" ]]; then
    cp -al "$web_root/current/downloads" "$release_dir/downloads"
fi
chmod -R a+rX "$release_dir"
if [[ -f /etc/caddy/Caddyfile ]]; then
    cp -a /etc/caddy/Caddyfile "/etc/caddy/Caddyfile.before-$release"
fi
caddy validate --config "$bundle_dir/Caddyfile" --adapter caddyfile
previous="$(readlink "$web_root/current" || true)"
ln -s "$release_dir" "$web_root/current-$release"
mv -Tf "$web_root/current-$release" "$web_root/current"
cp "$bundle_dir/Caddyfile" /etc/caddy/Caddyfile
chmod 644 /etc/caddy/Caddyfile
if ! systemctl enable --now caddy || ! systemctl reload caddy; then
    if [[ -n "$previous" ]]; then
        ln -s "$previous" "$web_root/rollback-$release"
        mv -Tf "$web_root/rollback-$release" "$web_root/current"
    fi
    if [[ -f "/etc/caddy/Caddyfile.before-$release" ]]; then
        cp "/etc/caddy/Caddyfile.before-$release" /etc/caddy/Caddyfile
        systemctl reload caddy || true
    fi
    exit 1
fi
systemctl status caddy --no-pager
echo "Website release: $release"
cat "$bundle_dir/deployment.json"
