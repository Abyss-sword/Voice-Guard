"""Run a fixed perturbation cleanup against the archived trajectory outputs."""
import argparse
from pathlib import Path
import shutil
import sys
from statistics import mean

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_quality_band_study import BASELINE, PARENT, outcome, read, source
from scripts.run_trajectory_study import NAME as TRAJECTORY
from vguard.embedding_retention import retain_embedding
from vguard.metrics.mcd import mcd
from vguard.metrics.staged import StagedEvaluator, gates
from vguard.perturbation_cleanup import clean_perturbation
from vguard.run_state import file_sha256, write_json
from vguard.vc.adainvc import convert, load_adainvc

NAME = "local_power_cleanup"
RETAINED = "embedding_retention"


def key(row):
    return row["utterance"], row["content"]


def selection(rows, name):
    prior = outcome(rows[TRAJECTORY])
    candidate = outcome(rows[name])
    return {
        "joint_not_worse": candidate["full_num"] >= prior["full_num"],
        "strict_not_worse": candidate["strict_num"] >= prior["strict_num"],
        "identity_not_worse": candidate["retained_identity"] >= prior["retained_identity"],
        "preserve_passing_refs": set(prior["passing_refs"]) <= set(candidate["passing_refs"]),
        "wer_not_worse": candidate["wer"] <= prior["wer"],
        "cer_not_worse": candidate["cer"] <= prior["cer"],
        "mean_mos_gain_at_least_0_01": candidate["mos"] >= prior["mos"] + .01,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--parent", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--retain-embedding", action="store_true")
    args = p.parse_args()
    name = RETAINED if args.retain_embedding else NAME
    torch.set_num_threads(1)
    archived = read(args.parent / "protocol.json")
    refs, contents = archived["references"], archived["contents"]
    result_path = args.parent / "results.json"
    if file_sha256(result_path) != read(args.parent / "selection.json")["results_sha256"]:
        raise ValueError("Parent results changed after selection")
    original_rows = read(result_path)["rows"]
    prior = {key(row): row for row in original_rows[TRAJECTORY]}
    archive = Path(read(PARENT)["output"])
    sources = [archive / (split + "-results.json") for split in ("development", "validation")]
    controls = {key(row): row for path in sources for row in read(path)["rows"] if row["profile"] == BASELINE}
    expected = {(u, c) for u in refs for c in contents}
    if controls.keys() != expected or prior.keys() != expected or len(prior) != len(original_rows[TRAJECTORY]):
        raise ValueError("Incomplete or duplicated archived pairs")
    args.out.mkdir(parents=True, exist_ok=False)
    files = [result_path, args.parent / "protocol.json", PARENT, *sources,
             Path(__file__), Path("vguard/perturbation_cleanup.py")]
    if args.retain_embedding:
        files.append(Path("vguard/embedding_retention.py"))
    write_json(args.out / "protocol.json", {
        "design": "Known development audio only. Quality selection against trajectory, fixed GE2E/MOSNet/Whisper.",
        "references": refs, "contents": contents, "profiles": [TRAJECTORY, name],
        "assets": {str(path): file_sha256(path) for path in files},
        "selection": "MOS gain >=0.01; no net joint, strict, identity, WER or CER regression; preserve prior passing originals.",
    })
    cache = args.out / "score-cache.json"
    shutil.copyfile(args.parent / "score-cache.json", cache)
    evaluator = StagedEvaluator(cache)
    model, config, attr = load_adainvc("checkpoints/adain-vc-official", "cuda")
    pp = config["preprocess"]
    texts = {u: source(u).with_suffix(".txt").read_text(encoding="utf-8").strip() for u in refs + contents}
    rows = {TRAJECTORY: [], name: []}
    for u in refs:
        a = controls[u, contents[0]]
        old = prior[u, contents[0]]
        clean_path = archive / "controls" / u / "original.wav"
        protected = args.parent / u / "defended.wav"
        if (file_sha256(clean_path) != a["original"]["sha256"]
                or file_sha256(protected) != old["protected_original_sha256"]):
            raise ValueError(f"Input changed for {u}")
        clean, sr = sf.read(clean_path, dtype="float32")
        noisy, sr2 = sf.read(protected, dtype="float32")
        if sr != pp["sample_rate"] or sr2 != sr:
            raise ValueError("Unexpected sample rate")
        wave, meta = clean_perturbation(clean, noisy, pp, "cuda")
        if args.retain_embedding:
            wave, meta = retain_embedding(model, clean, noisy, wave, pp, attr)
        job = args.out / u
        job.mkdir()
        path = job / "defended.wav"
        sf.write(path, wave, sr, subtype="PCM_16")
        wave, _ = sf.read(path, dtype="float32")
        score = evaluator.score(path, texts[u])
        snr = float(10 * np.log10(np.mean(clean**2) / max(np.mean((wave-clean)**2), 1e-20)))
        write_json(job / "cleanup.json", {**meta, "exported_snr_db": snr})
        common = {
            "utterance": u, "profile": name, "protected_original_sha256": score["sha256"],
            "original_identity_retained": score["asv_ge2e"] == u.split("_")[0],
            "original_mos": score["mos_original"], "original_wer": score["wer_small_en"],
            "original_cer": score["cer_small_en"], "cohort": old["cohort"], "snr_db": snr,
            "mcd_diagnostic": mcd(clean, wave, sr, use_dtw=False),
        }
        for c in contents:
            archived_row = controls[u, c]
            if archived_row["clean_vc"]["sha256"] != prior[u, c]["clean_vc_sha256"]:
                raise ValueError("Paired clean conversion changed")
            out = job / (c + ".wav")
            convert(model, config, attr, str(source(c)), str(path), str(out), "cuda")
            converted = evaluator.score(out, texts[c])
            rows[TRAJECTORY].append(prior[u, c])
            rows[name].append({
                **common, "content": c, "clean_vc_sha256": prior[u, c]["clean_vc_sha256"],
                "protected_vc_sha256": converted["sha256"],
                "gate": gates(u, a["original"], archived_row["clean_vc"], score, converted),
            })
        summaries = {label: outcome(records) for label, records in rows.items()}
        write_json(args.out / "results.json", {"rows": rows, "summary": summaries})
        print(f"{u}: {len(rows[name])}/{len(expected)} pairs; "
              f"joint {summaries[TRAJECTORY]['full_num']} vs {summaries[name]['full_num']}", flush=True)
    checks = selection(rows, name)
    write_json(args.out / "selection.json", {"selected": name if all(checks.values()) else None,
              "checks": {name: checks}, "results_sha256": file_sha256(args.out / "results.json"),
              "mean_snr_db": {name: mean(r["snr_db"] for r in records) for name, records in rows.items()}})


if __name__ == "__main__":
    main()
