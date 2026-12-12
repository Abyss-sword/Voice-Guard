"""Paired development study on both previously observed AdaIN cohorts."""
import argparse
from pathlib import Path
import shutil
import sys
from statistics import mean

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.run_quality_band_study import BASELINE, PARENT, decision, outcome, read, source
from vguard.metrics.mcd import mcd
from vguard.metrics.staged import StagedEvaluator, gates
from vguard.run_state import file_sha256, write_json
from vguard.trajectory_recovery import restore_trajectory
from vguard.vc.adainvc import convert, load_adainvc


NAME = "trajectory_22db"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    parent = read(PARENT)
    archive = Path(parent["output"])
    refs = parent["development"] + parent["validation"]
    contents = parent["evaluation_contents"]
    holdout = Path("outputs/adain-fresh-cohort.json")
    if len(set(refs)) != len(refs) or set(read(holdout)["references"]) & set(refs):
        raise ValueError("Duplicate target or overlap with the frozen holdout")
    sources = [archive / f"{split}-results.json" for split in ("development", "validation")]
    assets = [PARENT, holdout, *sources, Path(__file__), Path("vguard/trajectory_recovery.py"),
              Path("vguard/metrics/staged.py"), Path("scripts/run_quality_band_study.py")]
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "protocol.json", {
        "design": "Both previously examined cohorts are development only; paired endpoints, no exclusions.",
        "references": refs, "contents": contents, "profiles": [BASELINE, NAME],
        "selection": "Existing joint, strict, identity, original-quality, MOS and WER gates",
        "assets": {str(p): file_sha256(p) for p in assets},
    })
    prior = {(r["utterance"], r["content"]): r for path in sources for r in read(path)["rows"]
             if r["profile"] == BASELINE}
    if prior.keys() != {(u,c) for u in refs for c in contents}:
        raise ValueError("Incomplete historical controls")
    cache = args.out / "score-cache.json"
    shutil.copyfile(archive / "score-cache.json", cache)
    evaluator = StagedEvaluator(cache)
    model, config, attr = load_adainvc("checkpoints/adain-vc-official", "cuda")
    pp = config["preprocess"]
    rows = {k: [] for k in (BASELINE, NAME)}
    for u in refs:
        split = "development" if u in parent["development"] else "validation"
        clean_path = archive / "controls" / u / "original.wav"
        baseline_path = archive / split / BASELINE / u / "defended.wav"
        ex = prior[u, contents[0]]
        for path, field in ((clean_path, "original"), (baseline_path, "defended")):
            if file_sha256(path) != ex[field]["sha256"]:
                raise ValueError(f"Historical {field} changed: {u}")
        original, sr = sf.read(clean_path, dtype="float32")
        base, base_sr = sf.read(baseline_path, dtype="float32")
        if sr != pp["sample_rate"] or base_sr != sr or original.shape != base.shape:
            raise ValueError("Incorrect reference layout")
        new_wave, trace = restore_trajectory(model, original, base, pp, attr)
        job = args.out / u
        job.mkdir()
        path = job / "defended.wav"
        sf.write(path, new_wave, sr, subtype="PCM_16")
        write_json(job / "optimization.json", trace)
        result = evaluator.score(path, source(u).with_suffix(".txt").read_text().strip())
        for method, score, wave in ((BASELINE, ex["defended"], base), (NAME, result, new_wave)):
            common = {
                "utterance": u, "profile": method, "protected_original_sha256": score["sha256"],
                "original_identity_retained": score["asv_ge2e"] == u.split("_")[0],
                "original_mos": score["mos_original"], "original_wer": score["wer_small_en"],
                "original_cer": score["cer_small_en"], "cohort": split,
                "snr_db": float(10*np.log10(np.mean(original**2) / max(np.mean((wave-original)**2), 1e-20))),
                "mcd_diagnostic": mcd(original, wave, sr, use_dtw=False),
            }
            for c in contents:
                r = prior[u, c]
                if method == BASELINE:
                    vc = r["protected_vc"]
                else:
                    out = job / (c + ".wav")
                    convert(model, config, attr, str(source(c)), str(path), str(out), "cuda")
                    vc = evaluator.score(out, source(c).with_suffix(".txt").read_text().strip())
                rows[method].append({**common, "content": c, "protected_vc_sha256": vc["sha256"],
                                     "clean_vc_sha256": r["clean_vc"]["sha256"],
                                     "gate": gates(u, ex["original"], r["clean_vc"], score, vc)})
        summaries = {k: outcome(v) for k, v in rows.items()}
        write_json(args.out / "results.json", {"rows": rows, "summary": summaries})
        print(f"{u}: {len(rows[BASELINE])}/{len(prior)} pairs; "
              f"joint {summaries[BASELINE]['full_num']} vs {summaries[NAME]['full_num']}", flush=True)
    selected = decision(summaries)
    selected["results_sha256"] = file_sha256(args.out / "results.json")
    selected["mean_snr_db"] = {name: mean(r["snr_db"] for r in records) for name, records in rows.items()}
    write_json(args.out / "selection.json", selected)


if __name__ == "__main__":
    main()
