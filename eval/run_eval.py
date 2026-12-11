"""Check the 10 questions against their source files.

Live answers are sent to the OpenAI API only when OPENAI_API_KEY is set.
Without a key, this script still checks that each expected phrase is in
the named sample file, and it does not invent answers.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

from eval.questions import QUESTIONS, read_source
from rag.evaluate import answer_matches_source, normalize

load_dotenv()


def grounding_report() -> list[tuple[int, str, bool]]:
    rows = []
    for item in QUESTIONS:
        source = normalize(read_source(item["source"]))
        ok = normalize(item["phrase"]) in source
        rows.append((item["id"], item["question"], ok))
    return rows


def main() -> int:
    print("Grounding: expected phrase is in the named source file")
    failed = 0
    for qid, question, ok in grounding_report():
        mark = "ok" if ok else "FAIL"
        print(f"  {qid:2d}  {mark}  {question}")
        if not ok:
            failed += 1

    if failed:
        print(f"\n{failed} question(s) are not grounded in the sample files.")
        return 1

    print(f"\n{len(QUESTIONS)} questions are grounded.")

    if not os.getenv("OPENAI_API_KEY"):
        print("OPENAI_API_KEY is not set, so live answers were not run.")
        return 0

    from rag.qa import answer_question

    print("\nLive answers")
    matched = 0
    for item in QUESTIONS:
        result = answer_question(item["question"])
        source_text = "\n".join(chunk["content"] for chunk in result["sources"])
        ok = answer_matches_source(result["answer"], source_text)
        matched += int(ok)
        mark = "match" if ok else "no match"
        print(f"  {item['id']:2d}  {mark}  {item['question']}")
    print(f"\n{matched} of {len(QUESTIONS)} answers matched a retrieved source.")
    return 0 if matched == len(QUESTIONS) else 1


if __name__ == "__main__":
    raise SystemExit(main())
