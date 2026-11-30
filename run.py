import argparse
import json
import sys
from pathlib import Path
from hec_pharmai.config import ROOT, load_config, missing_assets

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/hec_pharmai.example.json")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--question")
    group.add_argument("--questions", type=Path, help="JSON list of question strings")
    group.add_argument("--check-assets", action="store_true", help="File presence only; no model loading/API calls")
    parser.add_argument("--verify-assets", action="store_true", help="Also hash model/corpus and check index count before inference")
    parser.add_argument("--output", type=Path, help="Write JSON answers to a NEW file")
    args = parser.parse_args()
    cfg = load_config(args.config)
    missing = missing_assets(cfg)
    if args.check_assets:
        print(json.dumps({"files_present": not missing, "missing": missing,
                          "scope": "File presence only; model/index contents and inference not verified"}, ensure_ascii=False, indent=2))
        return 1 if missing else 0
    if missing:
        parser.error("Missing assets:\n" + "\n".join(missing))
    questions = [args.question] if args.question is not None else json.loads(args.questions.read_text(encoding="utf-8-sig"))
    if not isinstance(questions, list) or not questions or any(not isinstance(q, str) or not q.strip() for q in questions):
        parser.error("Expected a nonempty JSON list of nonempty question strings")
    if args.output and args.output.exists():
        parser.error("Output already exists; choose a new path")
    from hec_pharmai.pipeline import HECPharmAI
    answers = []
    with HECPharmAI(cfg, verify_assets=args.verify_assets) as app:
        for question in questions:
            print(f"Question: {question}", file=sys.stderr)
            chunks = []
            for chunk in app.stream(question):
                chunks.append(chunk)
                print(chunk, end="", flush=True)
            print()
            answers.append({"question": question, "answer": "".join(chunks)})
    if args.output:
        with args.output.open("x", encoding="utf-8") as handle:
            json.dump(answers, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
