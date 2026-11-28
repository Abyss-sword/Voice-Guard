"""Verify the public website and optionally submit real audio through its proxy."""
from __future__ import annotations

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
import time
from urllib.parse import urljoin
from urllib.request import Request, urlopen
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from deploy.prepare_public import METHOD, public_origin
from vguard.run_state import write_json


def get(url):
    with urlopen(url, timeout=30) as response:
        return response.read()


def verify(origin, audio=None):
    origin = public_origin(origin)
    start = time.monotonic()
    homepage = get(origin + "/")
    assert b'id="root"' in homepage, "Frontend entry not served"
    method = json.loads(get(origin + f"/methods/{METHOD}.json"))
    endpoint = origin + "/api/process"
    assert method["adapter"]["endpoint"] == endpoint, "Frontend still points to another adapter"
    health = json.loads(get(origin + "/api/health"))
    assert health["status"] == "ok", "GPU adapter is not ready"
    result = {"origin": origin, "homepage": True, "endpoint": endpoint, "health": health,
              "real_audio_tested": False}
    if audio:
        import numpy as np
        import soundfile as sf
        boundary = uuid.uuid4().hex
        fields = {"method_id": METHOD, "parameters": json.dumps({"fast_mode": True, "method": "vg"})}
        parts = []
        for name, value in fields.items():
            parts.append((f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n').encode())
        parts.extend([(f'--{boundary}\r\nContent-Disposition: form-data; name="defend_audio"; filename="input.wav"\r\n'
                       'Content-Type: audio/wav\r\n\r\n').encode(), audio.read_bytes(),
                      f'\r\n--{boundary}--\r\n'.encode()])
        request = Request(endpoint, data=b"".join(parts),
                          headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
        with urlopen(request, timeout=3600) as response:
            output = json.load(response)
        assert len(output["artifacts"]) == 6, "Expected five audio files and one report"
        artifacts = []
        for item in output["artifacts"]:
            url = urljoin(endpoint, item["url"])
            assert url.startswith(origin + "/api/files/"), "Artifact escapes the public proxy"
            data = get(url)
            saved = {"filename": item["filename"], "url": url, "bytes": len(data),
                     "sha256": hashlib.sha256(data).hexdigest()}
            if item["kind"] == "audio":
                wave, sr = sf.read(BytesIO(data))
                assert len(wave) and np.isfinite(wave).all(), "Invalid audio output"
                saved.update(sample_rate=sr, samples=len(wave))
            else:
                json.loads(data)
            artifacts.append(saved)
        result.update(real_audio_tested=True, meta=output["meta"], artifacts=artifacts)
    result["elapsed_s"] = round(time.monotonic() - start, 2)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--origin", required=True)
    parser.add_argument("--audio", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = verify(args.origin, args.audio)
    write_json(args.out, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
