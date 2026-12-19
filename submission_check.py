import json
from pathlib import Path


def main():
    base = Path(__file__).resolve().parent
    required = [
        "README.md",
        "memo.md",
        "model_card.md",
        "gate_evidence.md",
        "requirements.txt",
        ".gitignore",
        "halden_project.py",
        "grouped_analysis.py",
        "llm_router.py",
        "submission_check.py",
        "mlflow.db",
        "eval40.csv",
        "artifacts/audit.json",
        "artifacts/classical_results.json",
        "artifacts/classical_eval40_predictions.csv",
        "artifacts/grouped_analysis.json",
        "artifacts/llm_results.json",
        "artifacts/gate_evidence.json",
        "halden_data_pack/halden_sample.csv",
        "halden_data_pack/eval_pool.csv",
        "halden_data_pack/drift_window.csv",
        "halden_data_pack/make_eval40.py",
        "halden_data_pack/build_sample.py",
        "halden_data_pack/make_drift.py",
    ]
    missing = [item for item in required if not (base / item).is_file()]
    pending = []

    llm_path = base / "artifacts" / "llm_results.json"
    if llm_path.exists():
        llm = json.loads(llm_path.read_text(encoding="utf-8"))
        if len(llm.get("results", [])) != 40:
            pending.append("LLM routing results must contain 40 eval-40 complaints.")
        replies = llm.get("reply_results", [])
        if len(replies) != 40 or any("routed_desk" not in item for item in replies):
            pending.append("Rerun the reply step against predicted desks (40 records).")
        else:
            route_by_id = {
                str(item["complaint_id"]): item["mapped_answer"]
                for item in llm["results"]
            }
            if any(
                item["routed_desk"] != route_by_id[str(item["complaint_id"])]
                for item in replies
            ):
                pending.append("Reply records must use each complaint's predicted desk.")
    else:
        pending.append("LLM results are missing.")

    gate_path = base / "artifacts" / "gate_evidence.json"
    if gate_path.exists():
        gate = json.loads(gate_path.read_text(encoding="utf-8"))
        if not all(
            gate.get(key)
            for key in (
                "original_prompt",
                "original_response",
                "corrected_prompt",
                "corrected_response",
            )
        ):
            pending.append("Gate evidence needs original and corrected prompts/responses.")
        if len(gate.get("critique", [])) < 2:
            pending.append("Gate critique must name at least two specific weaknesses.")
    else:
        pending.append("Generate real corrected-prompt evidence with --gate 8441342.")

    classical_path = base / "artifacts" / "classical_results.json"
    if classical_path.exists():
        classical = json.loads(classical_path.read_text(encoding="utf-8"))
        if "eval40_comparison" not in classical:
            pending.append("Score both routers on the same eval-40.")

    memo_path = base / "memo.md"
    if memo_path.exists() and "PENDING" in memo_path.read_text(encoding="utf-8"):
        pending.append("Replace pending status in memo.md with final evidence.")

    print("Missing files:")
    print("\n".join(f"- {item}" for item in missing) if missing else "- none")
    print("\nRemaining evidence:")
    print("\n".join(f"- {item}" for item in pending) if pending else "- none")
    if missing or pending:
        print("\nSUBMISSION NOT READY")
        raise SystemExit(1)
    print("\nSUBMISSION READY")


if __name__ == "__main__":
    main()
