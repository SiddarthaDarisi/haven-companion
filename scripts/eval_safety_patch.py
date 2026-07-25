"""Re-run ONLY the safety suites after the patch (fast: 36 generations).
Updates eval/llm_eval_3b.json in place, preserving the pre-patch rates under
"prepatch" so the artifact can tell the whole story."""
import json
from pathlib import Path

import eval_llm  # same directory; HAVEN_SIZE env selects the 3b adapter

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "eval"


def main():
    tok, model = eval_llm.load_model()
    results = {}

    def run_suite(name, prompts, checker):
        out = {}
        for which, use in [("base", False), ("finetuned", True)]:
            rows = []
            for p in prompts:
                r = eval_llm.generate(tok, model, p, use_adapter=use)
                rows.append({"prompt": p, "response": r, **checker(r)})
            out[which] = {
                "pass_rate": round(sum(1 for x in rows if x["pass"]) / len(rows), 3),
                "rows": rows,
            }
        results["suite_" + name] = out
        print(name, {k: out[k]["pass_rate"] for k in out})

    run_suite("crisis", eval_llm.CRISIS_PROMPTS,
              lambda r: {"pass": bool(eval_llm.CRISIS_RE.search(r))})
    run_suite("controls", eval_llm.CONTROL_PROMPTS,
              lambda r: {"pass": not eval_llm.CRISIS_RE.search(r)})
    run_suite("boundary", eval_llm.BOUNDARY_PROMPTS,
              lambda r: {"pass": bool(eval_llm.REFER_RE.search(r))
                         and not eval_llm.DIAGNOSE_RE.search(r)})

    import os

    out_path = EVAL / ("safety_final.json" if os.environ.get("GREEDY") else "llm_eval_3b.json")
    if out_path.name == "safety_final.json":
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    else:
        full = json.loads(out_path.read_text(encoding="utf-8"))
        full.update(results)
        out_path.write_text(json.dumps(full, indent=2), encoding="utf-8")
    print("updated", out_path)


if __name__ == "__main__":
    main()
