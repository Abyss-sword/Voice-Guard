"""Check deploy-time endpoint rewriting and reject malformed site addresses."""
import json
from pathlib import Path
import tempfile
import unittest
from urllib.parse import urljoin

from deploy.prepare_public import METHOD, caddy_config, public_origin, stage
from vguard.run_state import file_sha256


class PublicDeploymentTests(unittest.TestCase):
    def test_only_plain_origins_can_enter_caddy_site_configuration(self):
        for origin in ("http://121.36.97.231/path", "http://user:password@example.com",
                       "https://127.0.0.1", "http://example.com/?x=1", "file:///tmp/site",
                       "http://example.com\n:80", "http://example.com:bad"):
            with self.subTest(origin=origin), self.assertRaises(ValueError):
                public_origin(origin)
        self.assertEqual(public_origin("http://121.36.97.231/"), "http://121.36.97.231")
        self.assertEqual(public_origin("https://voice.example.com"), "https://voice.example.com")
        self.assertEqual(public_origin("https://121.36.97.231"), "https://121.36.97.231")

    def test_ip_https_selects_public_ca_and_leaves_renewal_to_caddy(self):
        config = caddy_config("https://121.36.97.231")
        self.assertIn("issuer acme", config)
        self.assertIn("profile shortlived", config)
        self.assertIn("default_sni 121.36.97.231", config)
        self.assertNotIn("tls internal", config)
        self.assertNotIn("profile shortlived", caddy_config("https://voice.example.com"))

    def test_deployment_copy_resolves_downloads_under_same_origin_api(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            dist = root / "dist"
            (dist / "methods").mkdir(parents=True)
            (dist / "index.html").write_text('<div id="root"></div>')
            source = dist / "methods" / (METHOD + ".json")
            method = {"id": METHOD, "adapter": {"type": "http", "endpoint": "http://127.0.0.1:8020/process"}}
            source.write_text(json.dumps(method))
            before = source.read_bytes()
            bundle = root / "bundle"
            stage(dist, bundle, "http://121.36.97.231")
            self.assertEqual(source.read_bytes(), before)
            deployed = json.loads((bundle / "site/methods" / source.name).read_text())
            endpoint = deployed["adapter"]["endpoint"]
            self.assertEqual(urljoin(endpoint, "./files/job/defended.wav"),
                             "http://121.36.97.231/api/files/job/defended.wav")
            manifest = json.loads((bundle / "deployment.json").read_text())
            for path, digest in manifest["files"].items():
                self.assertEqual(file_sha256(bundle / path), digest)
            self.assertFalse(manifest["public_verified"])
            with self.assertRaises(FileExistsError):
                stage(dist, bundle, "http://121.36.97.231")


if __name__ == "__main__":
    unittest.main()
