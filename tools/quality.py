#!/usr/bin/env python3
"""Quality gate: score a GGUF against the F16 reference (wikitext-2 test, n_ctx 512, 100 chunks) on the RX 6400.
  tools/quality.py <model.gguf> <tag>     -> results/quality/<tag>.json (+ .log)
  tools/quality.py --parse <log> <tag>    -> re-parse an existing log
Other engines must write the same JSON fields (mean_kld, same_top_p, ppl_ratio, ...) from the same scored positions."""
import json, os, re, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REF = Path.home() / "models/ref/qwen3-4b-2507-f16-wt2-c512-100.kld"
FIELDS = {"ppl": r"Mean PPL\(Q\)\s*:\s*([\d.]+)", "ppl_base": r"Mean PPL\(base\)\s*:\s*([\d.]+)",
          "ppl_ratio": r"Mean PPL\(Q\)/PPL\(base\)\s*:\s*([\d.]+)", "mean_kld": r"Mean\s+KLD:\s*([\d.]+)",
          "kld_p99": r"99\.0%\s+KLD:\s*([\d.]+)", "max_kld": r"Maximum KLD:\s*([\d.]+)",
          "rms_dp_pct": r"RMS Δp\s*:\s*([\d.]+)", "same_top_p_pct": r"Same top p:\s*([\d.]+)"}


def parse(log):
    t = Path(log).read_text()
    out = {k: float(m.group(1)) for k, rx in FIELDS.items() if (m := re.search(rx, t))}
    assert len(out) == len(FIELDS), f"missing fields in {log}: {set(FIELDS) - set(out)}"
    return out


def main():
    if sys.argv[1] == "--parse":
        log, tag, model = sys.argv[2], sys.argv[3], None
    else:
        model, tag = sys.argv[1], sys.argv[2]
        log = ROOT / f"results/quality/{tag}.log"
        with open(log, "w") as f:
            subprocess.run([str(ROOT / "native/engines/llamacpp/build/bin/llama-perplexity"), "-m", model, "-ngl", "99", "-c", "512",
                            "--kl-divergence-base", str(REF), "--kl-divergence"], stdout=f, stderr=subprocess.STDOUT, check=True,
                           env=dict(os.environ, GGML_VK_VISIBLE_DEVICES="0"))
    res = {"tag": tag, "model": model and Path(model).name, "reference": REF.name, **parse(log)}
    Path(ROOT / f"results/quality/{tag}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


if __name__ == "__main__":
    main()
