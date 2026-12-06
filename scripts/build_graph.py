"""
Load the downloaded recalls into Neo4j as a knowledge graph (stage A: the
structured fields, no LLM needed).

    python -m scripts.build_graph                 # load data/recalls/recalls.json
    python -m scripts.build_graph --reset         # delete the old graph first

Graph (stage A):

    (:Maker {name})-[:MAKES]->(:Vehicle {key, make, model, year})
    (:Vehicle)-[:AFFECTED_BY]->(:Recall {campaign, date, manufacturer,
                                         summary, consequence, remedy, notes})
    (:Recall)-[:CONCERNS]->(:Component {name})          e.g. "AIR BAGS:FRONTAL"
    (:Component)-[:PART_OF]->(:Component)               "AIR BAGS:FRONTAL" -> "AIR BAGS"

Stage B (later) adds FailureMode, Cause and Consequence nodes extracted by the LLM.

Connection settings come from .env (never commit it):
    NEO4J_URI=neo4j+s://xxxx.databases.neo4j.io
    NEO4J_USERNAME=neo4j
    NEO4J_PASSWORD=...
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

CONSTRAINTS = [
    "CREATE CONSTRAINT maker_name IF NOT EXISTS FOR (n:Maker) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT vehicle_key IF NOT EXISTS FOR (n:Vehicle) REQUIRE n.key IS UNIQUE",
    "CREATE CONSTRAINT recall_campaign IF NOT EXISTS FOR (n:Recall) REQUIRE n.campaign IS UNIQUE",
    "CREATE CONSTRAINT component_name IF NOT EXISTS FOR (n:Component) REQUIRE n.name IS UNIQUE",
]

LOAD = [
    # recalls
    """
    UNWIND $rows AS row
    MERGE (r:Recall {campaign: row.campaign})
      SET r.date = row.date, r.manufacturer = row.manufacturer,
          r.summary = row.summary, r.consequence = row.consequence,
          r.remedy = row.remedy, r.notes = row.notes
    """,
    # makers and vehicles
    """
    UNWIND $rows AS row
    MATCH (r:Recall {campaign: row.campaign})
    UNWIND row.vehicles AS v
    MERGE (m:Maker {name: v.make})
    MERGE (veh:Vehicle {key: v.key})
      SET veh.make = v.make, veh.model = v.model, veh.year = v.year
    MERGE (m)-[:MAKES]->(veh)
    MERGE (veh)-[:AFFECTED_BY]->(r)
    """,
    # components, linked to their parent component
    """
    UNWIND $rows AS row
    MATCH (r:Recall {campaign: row.campaign})
    UNWIND row.components AS c
    MERGE (comp:Component {name: c.name})
    FOREACH (_ IN CASE WHEN c.name = row.component THEN [1] ELSE [] END |
      MERGE (r)-[:CONCERNS]->(comp))
    FOREACH (parent IN CASE WHEN c.parent IS NULL THEN [] ELSE [c.parent] END |
      MERGE (p:Component {name: parent})
      MERGE (comp)-[:PART_OF]->(p))
    """,
]


def iso_date(text: str) -> str:
    """NHTSA dates come as dd/mm/yyyy; store yyyy-mm-dd so they sort correctly."""
    for fmt in ("%d/%m/%Y", "%Y%m%d", "%Y-%m-%d", "%m/%d/%Y"):
        try:
            return datetime.strptime(text.strip(), fmt).date().isoformat()
        except (ValueError, AttributeError):
            continue
    return text or ""


def component_chain(name: str) -> list[dict]:
    """'AIR BAGS:FRONTAL:DRIVER SIDE' -> nodes for each level, each linked to its parent."""
    parts = [p.strip() for p in (name or "").split(":") if p.strip()]
    chain = []
    for i in range(len(parts)):
        chain.append({"name": ":".join(parts[:i + 1]),
                      "parent": ":".join(parts[:i]) if i else None})
    return chain


def to_row(record: dict) -> dict:
    return {
        "campaign": record["campaign"],
        "date": iso_date(record.get("report_date", "")),
        "manufacturer": record.get("manufacturer", ""),
        "summary": record.get("summary", ""),
        "consequence": record.get("consequence", ""),
        "remedy": record.get("remedy", ""),
        "notes": record.get("notes", ""),
        "vehicles": [{"make": v["make"].upper(), "model": v["model"].upper(),
                      "year": int(v["year"]) if str(v["year"]).isdigit() else None,
                      "key": f"{v['make'].upper()}|{v['model'].upper()}|{v['year']}"}
                     for v in record.get("vehicles", [])],
        "component": ":".join(p.strip() for p in (record.get("component") or "").split(":") if p.strip()),
        "components": component_chain(record.get("component", "")),
    }


def connect():
    from neo4j import GraphDatabase
    load_dotenv()
    uri = os.getenv("NEO4J_URI")
    user = os.getenv("NEO4J_USERNAME") or os.getenv("NEO4J_USER") or "neo4j"
    password = os.getenv("NEO4J_PASSWORD")
    if not uri or not password:
        sys.exit("Missing NEO4J_URI or NEO4J_PASSWORD in .env")
    driver = GraphDatabase.driver(uri, auth=(user, password))
    driver.verify_connectivity()
    return driver, os.getenv("NEO4J_DATABASE") or None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data/recalls/recalls.json"))
    parser.add_argument("--reset", action="store_true", help="delete all nodes first")
    parser.add_argument("--batch", type=int, default=50)
    args = parser.parse_args(argv)

    records = json.loads(args.data.read_text(encoding="utf-8"))
    rows = [to_row(r) for r in records]
    driver, database = connect()
    with driver.session(database=database) as session:
        if args.reset:
            session.run("MATCH (n) DETACH DELETE n").consume()
            print("Old graph deleted.")
        for statement in CONSTRAINTS:
            session.run(statement).consume()
        for start in range(0, len(rows), args.batch):
            for statement in LOAD:
                session.run(statement, rows=rows[start:start + args.batch]).consume()
            print(f"  loaded {min(start + args.batch, len(rows))}/{len(rows)} recalls")
        counts = session.run(
            "MATCH (n) RETURN labels(n)[0] AS label, count(*) AS n ORDER BY n DESC").data()
        links = session.run("MATCH ()-[r]->() RETURN count(r) AS n").single()["n"]
    driver.close()

    print("\nGraph contents:")
    for row in counts:
        print(f"  {row['n']:6d}  {row['label']}")
    print(f"  {links:6d}  relationships")
    return 0


if __name__ == "__main__":
    sys.exit(main())