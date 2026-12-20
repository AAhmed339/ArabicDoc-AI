"""Score data/heldout2/questions.json once (independent check) and write reports/heldout2.json.

Each expected item is a list of acceptable spellings; an answer is correct when every item is found in it.
expected=null: correct only if the system declines."""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from arabicdoc import agent  # noqa: E402
from arabicdoc.service import DocumentLibrary  # noqa: E402


def main() -> None:
    spec = json.loads((ROOT / "data/heldout2/questions.json").read_text(encoding="utf-8"))
    lib = DocumentLibrary()
    files = [p for p in sorted((ROOT / "data/samples").glob("*")) if p.suffix.lower() != ".md"]
    files += sorted((ROOT / "data/heldout").glob("*_*.*"))
    for p in files:
        lib.add_file(p.name, p.read_bytes())
    rows = []
    for item in spec["questions"]:
        t = time.time()
        res = agent.run(lib, item["q"])
        a = res.answer
        text = getattr(a, "text", "") if res.intent == "qa" else str(getattr(a, "value", a))
        answered = bool(getattr(a, "answered", res.intent != "qa"))
        if item["expected"] is None:
            ok = not answered
        else:
            norm = text.replace("٬", ",")
            ok = answered and all(any(v in norm for v in alts) for alts in item["expected"])
        rows.append({"question": item["q"], "kind": item["kind"], "correct": ok, "answered": answered,
                     "answer": text[:400], "seconds": round(time.time() - t, 2)})
        print(("PASS " if ok else "FAIL ") + item["q"] + "\n   -> " + text[:200].replace("\n", " | "))
    head = (ROOT / ".git/HEAD").read_text().strip()
    ref = ROOT / ".git" / head[5:] if head.startswith("ref: ") else None
    commit = (ref.read_text().strip() if ref and ref.exists() else head)[:7]
    out = {"date": time.strftime("%Y-%m-%d"), "code_version": commit + " (+ working tree)", "n": len(rows),
           "correct": sum(r["correct"] for r in rows), "documents": len(files), "set": spec["note"],
           "status": "re-run after fixes prompted by the first run (reports/heldout2_first_run.json): NOT independent",
           "cases": rows}
    (ROOT / "reports/heldout2.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"heldout2: {out['correct']}/{out['n']}")


if __name__ == "__main__":
    main()
