"""Regression tests for real upload rates, missing ASV, and invalid API parameters."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.parse import urljoin

from fastapi.testclient import TestClient
import numpy as np
import soundfile as sf

spec = importlib.util.spec_from_file_location("voiceguard_adapter", Path(__file__).parents[1]/"platform/service/adapter.py")
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)


class PlatformContractTests(unittest.TestCase):
    def test_auto_speaker_uses_upload_sample_rate_and_downmixes(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td)/"stereo.wav"
            wav = np.sin(2*np.pi*220*np.arange(22050)/22050).astype(np.float32)*.1
            sf.write(path, np.stack((wav,wav),axis=1),22050)
            pipe = Mock(pp={"sample_rate":24000})
            pipe._ecapa_asv.return_value = {"pred":"p225"}
            self.assertEqual(adapter._auto_speaker(pipe,str(path)),"p225")
            actual = pipe._ecapa_asv.call_args.args[0]
            self.assertEqual(actual.ndim,1)
            self.assertLessEqual(abs(len(actual)-24000),1)  # fractional resampling rounds up

    def test_rejects_invalid_api_parameters_instead_of_clamping_or_truthy_strings(self):
        for params in ({"eps":float("nan")},{"eps":0},{"eps":.4},{"eps":"0.05"},
                       {"fast_mode":"false"},{"preserve_context":"yes"},{"method":"unknown"},
                       {"target_speaker":225},{"target_speaker":"p" * 17}):
            with self.assertRaises(ValueError): adapter.parse_parameters(params)
        self.assertEqual(adapter.parse_parameters({}),(.05,True,False,"vg"))
        self.assertEqual(adapter.parse_parameters({"method":"vg-projected","preserve_context":True}),
                         (.05,True,True,"vg-projected"))

    def test_multipart_reports_user_errors_and_keeps_invalid_inputs_out_of_compute(self):
        with tempfile.TemporaryDirectory() as td, TestClient(adapter.app) as client:
            args = SimpleNamespace(method_id="group_42_voice_guard", out_dir=td, iters1=3000, iters2=1500)
            pipe = Mock(speakers=["p225"])
            form = {"method_id": args.method_id, "parameters": "{}"}
            bad_wav = {"defend_audio": ("looks-valid.wav", b"not an audio file", "audio/wav")}
            with patch.multiple(adapter, ARGS=args, PIPE=pipe):
                for fields, files, status in (
                    ({**form, "method_id": "wrong_id"}, bad_wav, 400),
                    ({**form, "parameters": "[]"}, bad_wav, 400),
                    (form, None, 400),
                    (form, bad_wav, 415),
                ):
                    response = client.post("/process", data=fields, files=files)
                    self.assertEqual(response.status_code, status)
                    self.assertIsInstance(response.json()["error"], str)
                with patch.object(adapter, "MAX_UPLOAD", 8):
                    self.assertEqual(client.post("/process", data=form, files=bad_wav).status_code, 413)
            pipe.protect.assert_not_called()
            self.assertFalse(list(Path(td).iterdir()))

    def test_success_results_use_relative_urls_and_keep_uploads_private(self):
        with tempfile.TemporaryDirectory() as td, TestClient(adapter.app) as client:
            jobs = Path(td) / "jobs"
            args = SimpleNamespace(method_id="group_42_voice_guard", out_dir=jobs, iters1=3000, iters2=1500)
            wav = Path(td) / "test.wav"
            sf.write(wav, np.sin(np.arange(8000) * 0.2) * 0.1, 8000)
            audio = wav.read_bytes()

            def protect(defend, target, reference, **options):
                self.assertEqual(Path(defend).read_bytes(), audio)
                self.assertEqual(Path(reference).read_bytes(), audio)
                self.assertEqual(target, "p225")
                self.assertTrue(options["preserve_context"])
                self.assertEqual(options["refine_steps"], 1000)
                self.assertEqual((options["iters1"], options["iters2"]), (3000, 1500))
                folder = Path(options["out_dir"])
                folder.mkdir(parents=True)
                for filename in adapter.AUDIO_RESULTS:
                    (folder / filename).write_bytes(audio)
                (folder / "report.json").write_text("{}", encoding="utf-8")
                return {"files": {"defended": str(folder / "defended.wav")}}

            pipe = Mock(speakers=["p225"])
            pipe.protect.side_effect = protect
            with patch.multiple(adapter, ARGS=args, PIPE=pipe):
                response = client.post("/process", data={"method_id": args.method_id, "parameters":
                    '{"target_speaker":"p225","fast_mode":false,"method":"vg-projected","preserve_context":true}'},
                    files={field: ("../../test.wav", audio, "audio/wav") for field in ("defend_audio", "adv_audio")})
                self.assertEqual(response.status_code, 200, response.text)
                result = response.json()
                self.assertEqual(len(result["artifacts"]), 6)
                for artifact in result["artifacts"]:
                    url = urljoin("http://testserver/process", artifact["url"])
                    download = client.get(url, headers={"Origin": "http://localhost:5173"})
                    self.assertEqual(download.status_code, 200)
                    self.assertEqual(download.headers["access-control-allow-origin"], "*")
                self.assertEqual(download.json()["files"], {"defended": "defended.wav"})
                defend, _, reference = pipe.protect.call_args.args
                self.assertFalse(Path(defend).exists() or Path(reference).exists())
                job_id = result["meta"]["job_id"]
                (jobs / job_id / "private.txt").write_text("private", encoding="utf-8")
                self.assertEqual(client.get(f"/files/{job_id}/private.txt").status_code, 404)


if __name__ == "__main__": unittest.main()
