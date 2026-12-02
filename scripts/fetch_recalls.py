"""
Download vehicle recalls from the public NHTSA recalls API and save them as
documents the RAG pipeline can index.

    python -m scripts.fetch_recalls                       # BMW + MINI, 2018-2025
    python -m scripts.fetch_recalls --makes BMW --years 2020 2024

Output:
    data/recalls/recalls.json        one record per recall campaign (all fields)
    data/recalls/docs/<campaign>.md  one readable document per campaign

The campaign number (e.g. 23V432000) is the citation for every answer.
NHTSA data is US public domain. No API key is needed.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import requests

API = "https://api.nhtsa.gov"
HEADERS = {"User-Agent": "graphrag-quality-assistant (research project)"}


def get_json(url: str, params: dict, retries: int = 3) -> dict:
    for attempt in range(1, retries + 1):
        try:
            response = requests.get(url, params=params, headers=HEADERS, timeout=30)
            if response.status_code == 400:      # unknown make/model/year combination
                return {}
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError) as error:
            if attempt == retries:
                print(f"  ! giving up on {params}: {error}", file=sys.stderr)
                return {}
            time.sleep(2 * attempt)
    return {}


def field(record: dict, *names: str) -> str:
    """NHTSA field names vary in case between endpoints; read them robustly."""
    lower = {key.lower(): value for key, value in record.items()}
    for name in names:
        value = lower.get(name.lower())
        if value not in (None, ""):
            return str(value).strip()
    return ""


def models_for(make: str, year: int) -> list[str]:
    data = get_json(f"{API}/products/vehicle/models",
                    {"modelYear": year, "make": make, "issueType": "r"})
    models = {field(item, "model") for item in data.get("results") or []}
    return sorted(m for m in models if m)


def recalls_for(make: str, model: str, year: int) -> list[dict]:
    data = get_json(f"{API}/recalls/recallsByVehicle",
                    {"make": make, "model": model, "modelYear": year})
    return data.get("results") or []


def collect(makes: list[str], years: list[int], pause: float) -> dict[str, dict]:
    campaigns: dict[str, dict] = {}
    for make in makes:
        for year in years:
            models = models_for(make, year)
            print(f"{make} {year}: {len(models)} models with recalls")
            for model in models:
                for item in recalls_for(make, model, year):
                    number = field(item, "NHTSACampaignNumber", "campaignNumber")
                    if not number:
                        continue
                    record = campaigns.setdefault(number, {
                        "campaign": number,
                        "manufacturer": field(item, "Manufacturer"),
                        "report_date": field(item, "ReportReceivedDate"),
                        "component": field(item, "Component"),
                        "summary": field(item, "Summary"),
                        "consequence": field(item, "Consequence"),
                        "remedy": field(item, "Remedy"),
                        "notes": field(item, "Notes"),
                        "vehicles": [],
                    })
                    vehicle = {"make": field(item, "Make") or make,
                               "model": field(item, "Model") or model,
                               "year": field(item, "ModelYear") or str(year)}
                    if vehicle not in record["vehicles"]:
                        record["vehicles"].append(vehicle)
                time.sleep(pause)
    return campaigns


def to_markdown(record: dict) -> str:
    vehicles = ", ".join(f"{v['make']} {v['model']} {v['year']}"
                         for v in sorted(record["vehicles"],
                                         key=lambda v: (v["make"], v["model"], v["year"])))
    sections = [
        f"# Recall {record['campaign']}: {record['component'] or 'Unknown component'}",
        f"Campaign: {record['campaign']}",
        f"Manufacturer: {record['manufacturer']}",
        f"Report date: {record['report_date']}",
        f"Component: {record['component']}",
        f"Affected vehicles: {vehicles}",
    ]
    for title, key in (("Summary", "summary"), ("Consequence", "consequence"),
                       ("Remedy", "remedy"), ("Notes", "notes")):
        if record[key]:
            sections.append(f"## {title}\n{record[key]}")
    return "\n\n".join(sections) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--makes", nargs="+", default=["BMW", "MINI"])
    parser.add_argument("--years", nargs=2, type=int, default=[2018, 2025],
                        metavar=("FROM", "TO"))
    parser.add_argument("--out", type=Path, default=Path("data/recalls"))
    parser.add_argument("--pause", type=float, default=0.2,
                        help="seconds between API calls, to be polite to the server")
    args = parser.parse_args(argv)

    years = list(range(args.years[0], args.years[1] + 1))
    campaigns = collect([m.upper() for m in args.makes], years, args.pause)
    if not campaigns:
        print("No recalls downloaded. Check your internet connection.", file=sys.stderr)
        return 1

    docs = args.out / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    records = sorted(campaigns.values(), key=lambda r: r["campaign"])
    (args.out / "recalls.json").write_text(json.dumps(records, indent=2, ensure_ascii=False),
                                           encoding="utf-8")
    for record in records:
        (docs / f"{record['campaign']}.md").write_text(to_markdown(record), encoding="utf-8")

    components = {}
    for record in records:
        top = (record["component"].split(":")[0] or "UNKNOWN").strip()
        components[top] = components.get(top, 0) + 1
    print(f"\nSaved {len(records)} recall campaigns to {args.out}")
    print("Most common components:")
    for name, count in sorted(components.items(), key=lambda kv: -kv[1])[:10]:
        print(f"  {count:4d}  {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
    