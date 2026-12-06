"""
Stage B of the knowledge graph: let a local LLM read every recall and extract
WHAT went wrong, WHY, and WHAT COULD HAPPEN, then add it to Neo4j.

    python -m scripts.extract_failures --limit 5          # quick test on 5 recalls
    python -m scripts.extract_failures                    # all recalls (resumes)
    python -m scripts.extract_failures --model qwen2.5:3b-instruct   # faster
    python -m scripts.extract_failures --only-load        # no LLM, just load saved results

New graph parts:

    (:Recall)-[:HAS_DEFECT]->(:FailureMode {name})
    (:FailureMode)-[:CAUSED_BY {campaign, evidence}]->(:Cause {name})
    (:FailureMode)-[:LEADS_TO {campaign, evidence}]->(:Consequence {name})

Every extracted item must come with a quote from the recall text, and the quote
is checked against the text. Items whose quote is not in the recall are dropped,
so the graph only holds facts that are written in the source.

Results are saved to data/recalls/extractions.jsonl after each recall, so a
stopped run continues where it left off.
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import sys
import time
from pathlib import Path

import requests

DEFAULT_MODEL = os.getenv("EXTRACT_MODEL", "qwen2.5:7b-instruct")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")

PROMPT = """You extract facts from a vehicle safety recall for a quality-engineering knowledge graph.

Use ONLY what the recall text says. Do not guess or add knowledge.

Return JSON:
{{"failure_modes": [
  {{"failure_mode": "<what goes wrong, 2-8 words>",
    "failure_quote": "<exact words copied from the text>",
    "causes": [{{"cause": "<why it happens, 2-8 words>", "quote": "<exact words from the text>"}}],
    "consequences": [{{"consequence": "<what can happen, 2-8 words>", "quote": "<exact words from the text>"}}]
  }}
]}}

Rules:
- Short, general phrases in lowercase, e.g. "inflator may rupture", "moisture in propellant", "increased risk of injury".
- A cause is WHY the part fails (a manufacturing, design, material or supplier problem). If the text gives no reason, use an empty list.
- Each quote must be copied exactly from the text below, 3-25 words.
- Usually there is one failure mode. Never more than three.

Component: {component}

Recall text:
{text}
"""


def loose(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", (text or "").lower()).split())


def quoted(quote: str, text: str, threshold: float = 0.85) -> bool:
    """True when the quote is in the text, allowing small copy differences
    (a changed word, "..." or a missing comma): at least 85% of the quote's
    words must match a passage of the same length, in the same order."""
    q = loose(quote).split()
    t = loose(text).split()
    if len(q) < 3:
        return False
    if " ".join(q) in " ".join(t) or "".join(q) in "".join(t):   # also "airbag" = "air bag"
        return True
    q = [w for w in q if w != "..."]
    best = 0.0
    for start in range(0, max(1, len(t) - len(q) + 1)):
        window = t[start:start + len(q) + 2]
        blocks = difflib.SequenceMatcher(None, q, window, autojunk=False).get_matching_blocks()
        best = max(best, sum(b.size for b in blocks) / len(q))
        if best >= threshold:
            return True
    return False


def short(phrase: str) -> str:
    return " ".join(re.sub(r"[^\w\s\-/]", " ", (phrase or "").lower()).split())[:80]


def ask_llm(record: dict, model: str, timeout: int) -> dict:
    text = "\n\n".join(p for p in (record.get("summary"), record.get("consequence")) if p)
    response = requests.post(f"{OLLAMA_URL}/api/chat", timeout=timeout, json={
        "model": model,
        "messages": [{"role": "user", "content": PROMPT.format(
            component=record.get("component", ""), text=text)}],
        "format": "json",
        "stream": False,
        "options": {"temperature": 0, "num_ctx": 4096, "num_predict": 600},
    })
    response.raise_for_status()
    return json.loads(response.json()["message"]["content"])


def clean(raw: dict, record: dict) -> list[dict]:
    """Keep only items whose quote really appears in the recall text."""
    text = " ".join(p for p in (record.get("summary"), record.get("consequence")) if p)
    result = []
    for fm in (raw.get("failure_modes") or [])[:3]:
        name = short(fm.get("failure_mode"))
        if not name or not quoted(fm.get("failure_quote", ""), text):
            continue
        result.append({
            "failure_mode": name,
            "evidence": fm.get("failure_quote", "").strip(),
            "causes": [{"name": short(c.get("cause")), "evidence": c.get("quote", "").strip()}
                       for c in fm.get("causes") or []
                       if short(c.get("cause")) and quoted(c.get("quote", ""), text)],
            "consequences": [{"name": short(c.get("consequence")), "evidence": c.get("quote", "").strip()}
                             for c in fm.get("consequences") or []
                             if short(c.get("consequence")) and quoted(c.get("quote", ""), text)],
        })
    return result


def report_drops(raw: dict, record: dict) -> None:
    text = " ".join(p for p in (record.get("summary"), record.get("consequence")) if p)
    print(f"    RAW: {json.dumps(raw, ensure_ascii=False)[:600]}")
    for fm in raw.get("failure_modes") or []:
        checks = [("failure", fm.get("failure_quote", ""))]
        checks += [("cause", c.get("quote", "")) for c in fm.get("causes") or []]
        checks += [("consequence", c.get("quote", "")) for c in fm.get("consequences") or []]
        for kind, quote in checks:
            if not quoted(quote, text):
                print(f"    DROPPED {kind}: quote not found in text -> {quote!r}")


LOAD = """
UNWIND $rows AS row
MATCH (r:Recall {campaign: row.campaign})
UNWIND row.failure_modes AS fm
MERGE (f:FailureMode {name: fm.failure_mode})
MERGE (r)-[d:HAS_DEFECT]->(f)
  SET d.evidence = fm.evidence
FOREACH (c IN fm.causes |
  MERGE (cause:Cause {name: c.name})
  MERGE (f)-[rel:CAUSED_BY {campaign: row.campaign}]->(cause)
    SET rel.evidence = c.evidence)
FOREACH (c IN fm.consequences |
  MERGE (con:Consequence {name: c.name})
  MERGE (f)-[rel:LEADS_TO {campaign: row.campaign}]->(con)
    SET rel.evidence = c.evidence)
"""

CONSTRAINTS = [
    "CREATE CONSTRAINT failure_name IF NOT EXISTS FOR (n:FailureMode) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT cause_name IF NOT EXISTS FOR (n:Cause) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT consequence_name IF NOT EXISTS FOR (n:Consequence) REQUIRE n.name IS UNIQUE",
]


def load_into_neo4j(rows: list[dict]) -> None:
    from scripts.build_graph import connect
    driver, database = connect()
    with driver.session(database=database) as session:
        for statement in CONSTRAINTS:
            session.run(statement).consume()
        for start in range(0, len(rows), 50):
            session.run(LOAD, rows=rows[start:start + 50]).consume()
        counts = session.run("""
            MATCH (n) WHERE n:FailureMode OR n:Cause OR n:Consequence
            RETURN labels(n)[0] AS label, count(*) AS n ORDER BY label""").data()
    driver.close()
    print("\nAdded to the graph:")
    for row in counts:
        print(f"  {row['n']:6d}  {row['label']}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data/recalls/recalls.json"))
    parser.add_argument("--out", type=Path, default=Path("data/recalls/extractions.jsonl"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--limit", type=int, help="only the first N recalls (for testing)")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--only-load", action="store_true", help="skip the LLM, load saved results")
    parser.add_argument("--no-load", action="store_true", help="extract only, do not touch Neo4j")
    parser.add_argument("--redo", action="store_true", help="extract again, even if saved before")
    parser.add_argument("--debug", action="store_true", help="print what the LLM answered and what was dropped")
    args = parser.parse_args(argv)

    records = json.loads(args.data.read_text(encoding="utf-8"))
    if args.limit:
        records = records[:args.limit]

    done = {}
    if args.out.exists() and not args.redo:
        for line in args.out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                item = json.loads(line)
                done[item["campaign"]] = item

    if not args.only_load:
        todo = [r for r in records if r["campaign"] not in done]
        print(f"{len(done)} already extracted, {len(todo)} to go (model {args.model})")
        if args.redo and args.out.exists():
            keep = [line for line in args.out.read_text(encoding="utf-8").splitlines()
                    if line.strip() and json.loads(line)["campaign"] not in {r["campaign"] for r in records}]
            args.out.write_text("".join(k + "\n" for k in keep), encoding="utf-8")
        with open(args.out, "a", encoding="utf-8") as out:
            for i, record in enumerate(todo, start=1):
                start = time.perf_counter()
                try:
                    raw = ask_llm(record, args.model, args.timeout)
                    items = clean(raw, record)
                    if args.debug:
                        report_drops(raw, record)
                except (requests.RequestException, ValueError, KeyError) as error:
                    print(f"  [{i}/{len(todo)}] {record['campaign']}: skipped ({error})")
                    continue
                entry = {"campaign": record["campaign"], "failure_modes": items}
                out.write(json.dumps(entry, ensure_ascii=False) + "\n")
                out.flush()
                done[record["campaign"]] = entry
                names = "; ".join(fm["failure_mode"] for fm in items) or "(nothing supported)"
                print(f"  [{i}/{len(todo)}] {record['campaign']} "
                      f"({time.perf_counter() - start:.0f}s): {names}")

    rows = [done[r["campaign"]] for r in records if r["campaign"] in done]
    with_cause = sum(any(fm["causes"] for fm in row["failure_modes"]) for row in rows)
    print(f"\n{len(rows)} recalls extracted, {with_cause} with a stated cause")
    if not args.no_load:
        load_into_neo4j(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())