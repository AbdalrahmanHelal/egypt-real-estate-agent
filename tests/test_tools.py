"""
Offline tests for the MCP tools: no API key, no network.

The fixture builds the synthetic dataset and features into a temp folder,
points the server at it, then calls each tool handler directly.
Run: pytest -q
"""

import asyncio
import importlib
import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "mcp_server"))

TARGET = "Rosetta Coast Group"


@pytest.fixture(scope="session")
def srv(tmp_path_factory):
    from data.generate_synthetic import generate
    from pipeline.features import add_features

    path = tmp_path_factory.mktemp("data") / "features.csv"
    add_features(generate(rows=3000, seed=1)).to_csv(path, index=False)
    os.environ["LISTINGS_FILE"] = str(path)
    os.environ["TARGET_DEVELOPER"] = TARGET
    import server
    return importlib.reload(server)


def call(srv, name, args=None):
    result = asyncio.run(srv.call_tool(name, args or {}))
    return json.loads(result[0].text)


def test_tools_are_registered(srv):
    names = {t.name for t in asyncio.run(srv.list_tools())}
    assert {"list_areas", "developer_benchmark", "search_units", "generate_chart"} <= names
    assert "developer_benchmark" in names


@pytest.mark.parametrize("name,args", [
    ("list_areas", {}),
    ("list_areas", {"coastal_only": True}),
    ("list_developers", {"min_listings": 10}),
    ("query_by_area", {"area": "new-cairo"}),
    ("query_by_area", {"area": "ain-sokhna", "unit_type": "Chalet"}),
    ("query_by_developer", {"developer": "nile crest"}),
    ("compare_prices", {"area": "new-cairo", "min_listings": 3}),
    ("get_price_stats", {"area": "new-capital-city", "unit_type": "Apartment"}),
    ("top_developers", {"n": 5}),
    ("get_price_by_unit_type", {}),
    ("search_units", {"coastal_only": True, "unit_type": "Chalet", "max_beds": 2, "max_results": 5}),
    ("installment_analysis", {"group_by": "unit_type"}),
    ("developer_benchmark", {}),
])
def test_tool_returns_data(srv, name, args):
    data = call(srv, name, args)
    assert "error" not in data, data


def test_coastal_filter(srv):
    data = call(srv, "list_areas", {"coastal_only": True})
    assert data["total"] > 0
    assert all(a["is_coastal"] for a in data["areas"])


def test_benchmark_defaults_to_target_and_excludes_it_from_market(srv):
    data = call(srv, "developer_benchmark", {})
    assert data["target"]["developer"] == [TARGET]
    competitors = {c["developer"] for c in data["top_competitors_in_target_areas"]}
    assert TARGET not in competitors
    assert data["area_breakdown"], "expected at least one shared area"


def test_benchmark_any_developer(srv):
    data = call(srv, "developer_benchmark", {"developer": "obelisk"})
    assert data["target"]["developer"] == ["Obelisk Homes"]


def test_unknown_developer_is_an_error(srv):
    data = call(srv, "developer_benchmark", {"developer": "does not exist"})
    assert "error" in data


def test_search_respects_filters(srv):
    data = call(srv, "search_units", {"area": "new-cairo", "max_price_egp": 10_000_000, "max_results": 50})
    assert all(r["full_price_egp"] <= 10_000_000 and r["area"] == "new-cairo" for r in data["listings"])
