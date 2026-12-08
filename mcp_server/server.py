"""
Real-estate MCP server
======================
Exposes the listings dataset (data/features.csv) as MCP tools that any
MCP client can call: Claude Desktop, the Gradio agent in this repo, or your own.

Tools
-----
  list_areas              all areas + listing counts
  list_developers         all developers + listing counts and tier
  query_by_area           stats + sample listings for an area
  query_by_developer      stats + listings for a developer
  compare_prices          side-by-side price/m2 table (area x developers)
  get_price_stats         price/m2 stats for an area / unit type / developer
  top_developers          developers ranked by median price/m2
  get_price_by_unit_type  unit types ranked by median price/m2
  search_units            multi-filter unit search
  installment_analysis    installment terms by developer, unit type or area
  developer_benchmark     one developer vs the rest of the market
  generate_chart          interactive Plotly chart (HTML)
  generate_dashboard      competitive comparison dashboard (HTML)

Run
---
  python mcp_server/server.py                 # stdio (Claude Desktop)
  python mcp_server/server.py --http          # SSE over HTTP on :8000
"""

import asyncio
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from mcp import types
from mcp.server import Server
from mcp.server.sse import SseServerTransport
from mcp.server.stdio import stdio_server

# ── Data ──────────────────────────────────────────────────────────────────────
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA_FILE = Path(os.getenv("LISTINGS_FILE", ROOT / "data" / "features.csv"))

# The developer that `developer_benchmark` compares against the market when the
# caller does not name one. Set it in .env to benchmark any developer.
TARGET_DEVELOPER = os.getenv("TARGET_DEVELOPER", "Rosetta Coast Group")

if not DATA_FILE.exists():
    sys.exit(f"[MCP] {DATA_FILE} not found. Run: python data/generate_synthetic.py && python pipeline/features.py")

print(f"[MCP] Loading dataset: {DATA_FILE}", file=sys.stderr)
DF_RAW = pd.read_csv(DATA_FILE, low_memory=False)

# Residential only, extreme outliers removed
DF = DF_RAW[
    DF_RAW["is_residential"].astype(bool) &
    ~DF_RAW["price_outlier"].astype(bool)
].copy()

# Normalised string columns for case-insensitive matching
for _col in ["area", "developer", "unit_type", "project"]:
    if _col in DF.columns:
        DF[f"{_col}_lc"] = DF[_col].str.lower().str.strip()

print(f"[MCP] Loaded {len(DF):,} residential rows | "
      f"{DF['developer'].nunique()} developers | "
      f"{DF['area'].nunique()} areas", file=sys.stderr)

# Category mappings
UNIT_CATEGORIES = {
    "residential": ["Apartment", "Villa", "Duplex", "Penthouse", "Studio", "Twinhouse", "Townhouse", "Loft", "Cabin", "Chalet"],
    "coastal": ["Chalet", "Studio", "Cabin", "Twinhouse", "Villa"],
    "land": ["Land"],
    "commercial": ["Office", "Shop", "Retail", "Administrative", "Commercial", "Clinic"]
}


# ── Utility helpers ───────────────────────────────────────────────────────────

def _clean(val):
    """Convert numpy types to Python native for JSON serialisation."""
    if isinstance(val, (np.integer,)):  return int(val)
    if isinstance(val, (np.floating,)): return round(float(val), 2)
    if isinstance(val, float) and np.isnan(val): return None
    return val

def _row_to_dict(row: pd.Series, cols: list) -> dict:
    return {c: _clean(row[c]) for c in cols if c in row.index}

def _df_stats(sub: pd.DataFrame, col: str) -> dict:
    s = sub[col].dropna()
    if len(s) == 0:
        return {"count": 0, "median": None, "mean": None, "min": None, "max": None, "p25": None, "p75": None}
    return {
        "count": int(len(s)),
        "median": _clean(s.median()),
        "mean":   _clean(s.mean()),
        "min":    _clean(s.min()),
        "max":    _clean(s.max()),
        "p25":    _clean(s.quantile(0.25)),
        "p75":    _clean(s.quantile(0.75)),
    }

def _filter_area(df: pd.DataFrame, area: str) -> pd.DataFrame:
    if not area: return df
    val = area.lower().strip()
    # Direct match
    res = df[df["area_lc"] == val]
    if not res.empty: return res
    # Fuzzy match: try slugified versions or stripping "city"/"settlement"
    slug = val.replace(" ", "-").replace("_", "-")
    res = df[df["area_lc"] == slug]
    if not res.empty: return res
    # Partial match fallback
    return df[df["area_lc"].str.contains(val, na=False)]

def _filter_developer(df: pd.DataFrame, developer: str) -> pd.DataFrame:
    if not developer: return df
    val = developer.lower().strip()
    # Try exact-ish first
    res = df[df["developer_lc"] == val]
    if not res.empty: return res
    # Then partial
    return df[df["developer_lc"].str.contains(val, na=False)]

def _filter_unit_type(df: pd.DataFrame, unit_type: str) -> pd.DataFrame:
    if not unit_type: return df
    val = unit_type.lower().strip()
    # Check categorical mapping
    if val in UNIT_CATEGORIES:
        cats = [c.lower() for c in UNIT_CATEGORIES[val]]
        return df[df["unit_type_lc"].isin(cats)]
    # Direct match
    return df[df["unit_type_lc"] == val]

def _sample_listings(sub: pd.DataFrame, n: int = 5) -> list[dict]:
    cols = ["developer", "project", "unit_type", "area", "area_m2",
            "beds", "baths", "full_price_egp", "price_per_m2",
            "installment_years", "price_segment", "developer_tier"]
    return [
        {c: _clean(r[c]) for c in cols if c in sub.columns}
        for _, r in sub.head(n).iterrows()
    ]

def _ok(data: dict | list) -> list[types.TextContent]:
    return [types.TextContent(type="text", text=json.dumps(data, ensure_ascii=False, indent=2))]

def _err(msg: str) -> list[types.TextContent]:
    return [types.TextContent(type="text", text=json.dumps({"error": msg}))]


# ── Server init ───────────────────────────────────────────────────────────────
server = Server("real-estate-egypt")


# ══════════════════════════════════════════════════════════════════════════════
# TOOL REGISTRY
# ══════════════════════════════════════════════════════════════════════════════
@server.list_tools()
async def list_tools() -> list[types.Tool]:
    return [
        types.Tool(
            name="list_areas",
            description=(
                "Return all real-estate areas in the dataset with listing counts, "
                "median price/m2, number of developers, and whether the area is coastal."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "coastal_only": {
                        "type": "boolean",
                        "description": "If true, return coastal areas only."
                    }
                },
            },
        ),
        types.Tool(
            name="list_developers",
            description=(
                "Return all developers with listing count, median price/m2, "
                "and developer tier (Economy / Mid-Market / Premium)."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "area": {"type": "string", "description": "Filter to a specific area (optional)."},
                    "tier": {"type": "string", "description": "Filter by developer tier: Economy, Mid-Market, Premium (optional)."},
                    "min_listings": {"type": "integer", "description": "Minimum listing count (default 5)."},
                },
            },
        ),
        types.Tool(
            name="query_by_area",
            description=(
                "Get detailed stats and sample listings for a specific area. "
                "Optionally filter by unit type."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "area":      {"type": "string", "description": "Area slug, e.g. 'new-capital-city', 'ain-sokhna'."},
                    "unit_type": {"type": "string", "description": "Optional unit type filter, e.g. 'Villa', 'Apartment'."},
                    "sample_n":  {"type": "integer", "description": "Number of sample listings to return (default 5)."},
                },
                "required": ["area"],
            },
        ),
        types.Tool(
            name="query_by_developer",
            description=(
                "Get stats and listings for a developer. "
                "Partial name match is supported (e.g. 'nile crest' matches 'Nile Crest Developments')."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "developer": {"type": "string", "description": "Developer name (partial match OK)."},
                    "area":      {"type": "string", "description": "Optional area filter."},
                    "unit_type": {"type": "string", "description": "Optional unit type filter."},
                    "sample_n":  {"type": "integer", "description": "Sample listings to return (default 5)."},
                },
                "required": ["developer"],
            },
        ),
        types.Tool(
            name="compare_prices",
            description=(
                "Compare median price/m2 across multiple developers within the same area. "
                "Returns a ranked table. If no developers specified, compares all developers in that area."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "area":       {"type": "string",  "description": "Area to compare within."},
                    "developers": {"type": "array", "items": {"type": "string"}, "description": "Optional list of developer names."},
                    "unit_type":  {"type": "string",  "description": "Optional unit type filter."},
                    "min_listings": {"type": "integer", "description": "Minimum listings per developer (default 3)."},
                },
                "required": ["area"],
            },
        ),
        types.Tool(
            name="get_price_stats",
            description=(
                "Return price/m2 statistics (count, median, mean, min, max, p25, p75) "
                "for a given area and optional unit type."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "area":      {"type": "string", "description": "Area slug."},
                    "unit_type": {"type": "string", "description": "Optional unit type."},
                    "developer": {"type": "string", "description": "Optional developer name."},
                },
                "required": ["area"],
            },
        ),
        types.Tool(
            name="top_developers",
            description=(
                "Return top N developers ranked by median price/m2, "
                "optionally filtered by area or unit type."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "n":          {"type": "integer", "description": "Number of developers to return (default 10)."},
                    "area":       {"type": "string",  "description": "Optional area filter."},
                    "unit_type":  {"type": "string",  "description": "Optional unit type filter."},
                    "order":      {"type": "string",  "description": "'desc' (most expensive first, default) or 'asc'."},
                    "min_listings": {"type": "integer", "description": "Minimum listings per developer (default 5)."},
                },
            },
        ),
        types.Tool(
            name="get_price_by_unit_type",
            description=(
                "Return median price/m2 ranked by unit type. Use this to determine which unit types are most/least expensive."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "area": {"type": "string", "description": "Optional area filter."},
                },
            },
        ),
        types.Tool(
            name="search_units",
            description=(
                "Flexible multi-filter unit search. Returns matching listings up to max_results."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "area":           {"type": "string",  "description": "Area filter (optional)."},
                    "developer":      {"type": "string",  "description": "Developer name filter (partial match, optional)."},
                    "unit_type":      {"type": "string",  "description": "Unit type filter (optional)."},
                    "min_price_egp":  {"type": "number",  "description": "Minimum full price in EGP (optional)."},
                    "max_price_egp":  {"type": "number",  "description": "Maximum full price in EGP (optional)."},
                    "min_price_m2":   {"type": "number",  "description": "Minimum price/m2 (optional)."},
                    "max_price_m2":   {"type": "number",  "description": "Maximum price/m2 (optional)."},
                    "min_beds":       {"type": "integer", "description": "Minimum bedrooms (optional)."},
                    "max_beds":       {"type": "integer", "description": "Maximum bedrooms (optional)."},
                    "min_area_m2":    {"type": "number",  "description": "Minimum unit size in m2 (optional)."},
                    "max_area_m2":    {"type": "number",  "description": "Maximum unit size in m2 (optional)."},
                    "price_segment":  {"type": "string",  "description": "Budget | Mid | Premium | Luxury (optional)."},
                    "developer_tier": {"type": "string",  "description": "Economy | Mid-Market | Premium (optional)."},
                    "coastal_only":   {"type": "boolean", "description": "If true, only coastal areas (optional)."},
                    "max_installment_years": {"type": "integer", "description": "Maximum installment plan duration (optional)."},
                    "max_results":    {"type": "integer", "description": "Max rows to return (default 10, max 50)."},
                    "sort_by":        {"type": "string",  "description": "Column to sort by: price_per_m2, full_price_egp, area_m2, installment_years (default: price_per_m2)."},
                    "sort_asc":       {"type": "boolean", "description": "Sort ascending if true (default: true)."},
                },
            },
        ),
        types.Tool(
            name="installment_analysis",
            description=(
                "Compare installment terms (years, monthly amount, burden ratio) "
                "across developers or unit types. Optional area + unit_type filters."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "group_by":  {"type": "string",  "description": "'developer' (default) or 'unit_type' or 'area'."},
                    "area":      {"type": "string",  "description": "Optional area filter."},
                    "unit_type": {"type": "string",  "description": "Optional unit type filter."},
                    "developer": {"type": "string",  "description": "Optional developer filter."},
                    "min_listings": {"type": "integer", "description": "Minimum listings per group (default 3)."},
                    "top_n":     {"type": "integer",  "description": "Return top N groups (default 15)."},
                },
            },
        ),
        types.Tool(
            name="developer_benchmark",
            description=(
                "Full competitive benchmark for one developer against the rest of the market: "
                "price/m2 premium overall and per area, unit-type mix, price-segment mix, "
                "installment terms, competitive index, the main competitors in its areas, "
                "and an area x unit-type detail table. If no developer is given, the "
                f"configured target developer ('{TARGET_DEVELOPER}') is used."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "developer": {"type": "string", "description": "Developer to benchmark (partial match OK). Optional."},
                    "area":      {"type": "string", "description": "Optional area filter (e.g. 'ain-sokhna')."},
                    "unit_type": {"type": "string", "description": "Optional unit type filter."},
                },
            },
        ),
        types.Tool(
            name="generate_chart",
            description=(
                "Generate an interactive Plotly chart (bar or line) and return it as HTML. "
                "Use this when the user asks for comparisons, trends, or visualizations."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "chart_type": {
                        "type": "string",
                        "description": "Chart type: 'bar' or 'line'.",
                        "enum": ["bar", "line"]
                    },
                    "title": {"type": "string", "description": "Chart title."},
                    "data": {
                        "type": "object",
                        "description": "Chart data as JSON. Single series: {\"labels\": [...], \"values\": [...]}. Multi-series: {\"labels\": [...], \"series\": {\"name1\": [...], \"name2\": [...]}}",
                    },
                    "xlabel": {"type": "string", "description": "X-axis label (optional)."},
                    "ylabel": {"type": "string", "description": "Y-axis label (optional)."},
                },
                "required": ["chart_type", "title", "data"],
            },
        ),
        types.Tool(
            name="generate_dashboard",
            description=(
                "Generate a competitive comparison dashboard (HTML) for one developer against its competitors. "
                "Use this when the user asks for a dashboard or a comprehensive comparison view."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Main dashboard title."},
                    "overview_stats": {
                        "type": "array",
                        "description": "List of stats e.g. [{\"label\": \"Listings\", \"value\": \"312\", \"subtext\": \"Across 4 areas\"}]"
                    },
                    "price_comparison": {
                        "type": "object",
                        "description": "Dict with 'max_value', 'unit_label', and 'rows'. rows format: [{\"developer\": \"...\", \"price\": 111000, \"display_price\": \"111K\", \"premium\": \"+17.6%\", \"is_target\": true, \"is_higher\": true}]"
                    },
                    "installment_comparison": {
                        "type": "array",
                        "description": "List of dicts e.g. [{\"developer\": \"...\", \"median_years\": 8, \"max_years\": 10, \"monthly\": \"145K\", \"badges\": {\"median_years\": \"best\", \"monthly\": \"lowest\"}}]"
                    }
                },
                "required": ["title", "overview_stats", "price_comparison", "installment_comparison"],
            },
        ),
    ]


# ══════════════════════════════════════════════════════════════════════════════
# TOOL IMPLEMENTATIONS
# ══════════════════════════════════════════════════════════════════════════════
@server.call_tool()
async def call_tool(name: str, arguments: dict) -> list[types.TextContent]:

    # ── list_areas ────────────────────────────────────────────────────────────
    if name == "list_areas":
        coastal_only = arguments.get("coastal_only", False)
        sub = DF[DF["is_coastal"]] if coastal_only else DF
        grp = sub.groupby("area").agg(
            listings       =("full_price_egp", "count"),
            median_price_m2=("price_per_m2",    "median"),
            median_price   =("full_price_egp",  "median"),
            developers     =("developer",       "nunique"),
            is_coastal     =("is_coastal",      "first"),
        ).reset_index().sort_values("listings", ascending=False)

        result = []
        for _, r in grp.iterrows():
            result.append({
                "area":            r["area"],
                "listings":        int(r["listings"]),
                "median_price_m2": _clean(r["median_price_m2"]),
                "median_price_egp":_clean(r["median_price"]),
                "developers":      int(r["developers"]),
                "is_coastal":      bool(r["is_coastal"]),
            })
        return _ok({"areas": result, "total": len(result)})

    # ── list_developers ───────────────────────────────────────────────────────
    elif name == "list_developers":
        area       = arguments.get("area", "")
        tier       = arguments.get("tier", "")
        min_list   = arguments.get("min_listings", 0) # Relaxed from 5 to 0 default
        sub = _filter_area(DF, area) if area else DF
        if tier:
            sub = sub[sub["developer_tier"].str.lower() == tier.lower()]

        grp = sub.groupby(["developer", "developer_tier"]).agg(
            listings       =("full_price_egp", "count"),
            median_price_m2=("price_per_m2",   "median"),
            median_price   =("full_price_egp", "median"),
            areas          =("area",           lambda x: sorted(x.unique().tolist())),
        ).reset_index()
        grp = grp[grp["listings"] >= min_list].sort_values("median_price_m2", ascending=False)

        result = []
        for _, r in grp.iterrows():
            result.append({
                "developer":       r["developer"],
                "tier":            r["developer_tier"],
                "listings":        int(r["listings"]),
                "median_price_m2": _clean(r["median_price_m2"]),
                "median_price_egp":_clean(r["median_price"]),
                "areas":           r["areas"],
            })
        return _ok({"developers": result, "total": len(result)})

    # ── query_by_area ─────────────────────────────────────────────────────────
    elif name == "query_by_area":
        area      = arguments.get("area", "")
        unit_type = arguments.get("unit_type", "")
        sample_n  = min(arguments.get("sample_n", 5), 20)

        sub = _filter_area(DF, area)
        if sub.empty:
            available = sorted(DF["area"].dropna().unique().tolist())
            return _err(f"Area '{area}' not found. Available: {available}")
        if unit_type:
            sub = _filter_unit_type(sub, unit_type)

        unit_mix = sub["unit_type"].value_counts().to_dict()
        seg_mix  = sub["price_segment"].value_counts(normalize=True).mul(100).round(1).to_dict() if "price_segment" in sub else {}

        devs = sub.groupby("developer")["price_per_m2"].agg(["median", "count"]) \
                  .rename(columns={"median": "median_price_m2", "count": "listings"}) \
                  .sort_values("median_price_m2", ascending=False).head(10)

        return _ok({
            "area":               area,
            "unit_type_filter":   unit_type or None,
            "total_listings":     len(sub),
            "price_per_m2_stats": _df_stats(sub, "price_per_m2"),
            "full_price_stats":   _df_stats(sub, "full_price_egp"),
            "area_m2_stats":      _df_stats(sub, "area_m2"),
            "installment_yrs_stats": _df_stats(sub, "installment_years"),
            "unit_type_mix":      unit_mix,
            "price_segment_mix":  seg_mix,
            "top_developers": [
                {"developer": d, "median_price_m2": _clean(r["median_price_m2"]), "listings": int(r["listings"])}
                for d, r in devs.iterrows()
            ],
            "sample_listings":    _sample_listings(sub.sort_values("price_per_m2"), sample_n),
        })

    # ── query_by_developer ────────────────────────────────────────────────────
    elif name == "query_by_developer":
        developer = arguments.get("developer", "")
        area      = arguments.get("area", "")
        unit_type = arguments.get("unit_type", "")
        sample_n  = min(arguments.get("sample_n", 5), 20)

        sub = _filter_developer(DF, developer)
        if sub.empty:
            return _err(f"Developer '{developer}' not found. Use list_developers to browse.")
        if area:      sub = _filter_area(sub, area)
        if unit_type: sub = _filter_unit_type(sub, unit_type)

        matched_names = sub["developer"].unique().tolist()
        areas_active  = sorted(sub["area"].dropna().unique().tolist())
        unit_mix      = sub["unit_type"].value_counts().to_dict()
        seg_mix       = sub["price_segment"].value_counts(normalize=True).mul(100).round(1).to_dict() if "price_segment" in sub else {}
        tier          = sub["developer_tier"].mode()[0] if "developer_tier" in sub.columns else "Unknown"

        return _ok({
            "matched_developers": matched_names,
            "developer_tier":     tier,
            "total_listings":     len(sub),
            "areas_active":       areas_active,
            "unit_type_mix":      unit_mix,
            "price_segment_mix":  seg_mix,
            "price_per_m2_stats": _df_stats(sub, "price_per_m2"),
            "full_price_stats":   _df_stats(sub, "full_price_egp"),
            "area_m2_stats":      _df_stats(sub, "area_m2"),
            "installment_yrs_stats": _df_stats(sub, "installment_years"),
            "installment_burden_stats": _df_stats(sub, "installment_burden_ratio"),
            "sample_listings":    _sample_listings(sub.sort_values("price_per_m2"), sample_n),
        })

    # ── compare_prices ────────────────────────────────────────────────────────
    elif name == "compare_prices":
        area        = arguments.get("area", "")
        developers  = arguments.get("developers", [])
        unit_type   = arguments.get("unit_type", "")
        min_list    = arguments.get("min_listings", 3)

        sub = _filter_area(DF, area)
        if sub.empty:
            return _err(f"Area '{area}' not found.")
        if unit_type: sub = _filter_unit_type(sub, unit_type)
        if developers:
            pattern = "|".join([d.lower() for d in developers])
            sub = sub[sub["developer_lc"].str.contains(pattern, na=False)]

        grp = sub.groupby("developer").agg(
            listings         =("price_per_m2",             "count"),
            median_price_m2  =("price_per_m2",             "median"),
            mean_price_m2    =("price_per_m2",             "mean"),
            median_full_price=("full_price_egp",           "median"),
            median_inst_years=("installment_years",        "median"),
            price_segment    =("price_segment",            lambda x: x.mode()[0] if len(x) else None),
            developer_tier   =("developer_tier",           lambda x: x.mode()[0] if len(x) else None),
            competitive_idx  =("competitive_index",        "median"),
        ).reset_index()
        grp = grp[grp["listings"] >= min_list].sort_values("median_price_m2", ascending=False)

        if grp.empty:
            return _err(f"No developers with >= {min_list} listings in '{area}'.")

        # Add rank and premium vs cheapest
        cheapest = grp["median_price_m2"].min()
        rows = []
        for rank, (_, r) in enumerate(grp.iterrows(), 1):
            rows.append({
                "rank":              rank,
                "developer":         r["developer"],
                "listings":          int(r["listings"]),
                "median_price_m2":   _clean(r["median_price_m2"]),
                "mean_price_m2":     _clean(r["mean_price_m2"]),
                "median_full_price": _clean(r["median_full_price"]),
                "median_inst_years": _clean(r["median_inst_years"]),
                "price_segment":     r["price_segment"],
                "developer_tier":    r["developer_tier"],
                "competitive_index": _clean(r["competitive_idx"]),
                "premium_vs_cheapest_pct": _clean(round((r["median_price_m2"] / cheapest - 1) * 100, 1)),
            })

        market_median = sub["price_per_m2"].median()
        return _ok({
            "area":                area,
            "unit_type_filter":    unit_type or None,
            "developers_compared": len(rows),
            "market_median_price_m2": _clean(market_median),
            "comparison_table":    rows,
        })

    # ── get_price_stats ───────────────────────────────────────────────────────
    elif name == "get_price_stats":
        area      = arguments.get("area", "")
        unit_type = arguments.get("unit_type", "")
        developer = arguments.get("developer", "")

        sub = _filter_area(DF, area)
        if sub.empty:
            return _err(f"Area '{area}' not found.")
        if unit_type: sub = _filter_unit_type(sub, unit_type)
        if developer: sub = _filter_developer(sub, developer)

        return _ok({
            "area":             area,
            "unit_type_filter": unit_type or None,
            "developer_filter": developer or None,
            "listings":         len(sub),
            "price_per_m2":     _df_stats(sub, "price_per_m2"),
            "full_price_egp":   _df_stats(sub, "full_price_egp"),
            "area_m2":          _df_stats(sub, "area_m2"),
        })

    # ── top_developers ────────────────────────────────────────────────────────
    elif name == "top_developers":
        n         = min(arguments.get("n", 10), 30)
        area      = arguments.get("area", "")
        unit_type = arguments.get("unit_type", "")
        order     = arguments.get("order", "desc")
        min_list  = arguments.get("min_listings", 5)

        sub = _filter_area(DF, area) if area else DF
        if unit_type: sub = _filter_unit_type(sub, unit_type)

        grp = sub.groupby(["developer", "developer_tier"]).agg(
            listings         =("price_per_m2",  "count"),
            median_price_m2  =("price_per_m2",  "median"),
            median_full_price=("full_price_egp", "median"),
            competitive_idx  =("competitive_index", "median"),
        ).reset_index()
        grp = grp[grp["listings"] >= min_list]
        grp = grp.sort_values("median_price_m2", ascending=(order == "asc")).head(n)

        rows = []
        for rank, (_, r) in enumerate(grp.iterrows(), 1):
            rows.append({
                "rank":              rank,
                "developer":         r["developer"],
                "tier":              r["developer_tier"],
                "listings":          int(r["listings"]),
                "median_price_m2":   _clean(r["median_price_m2"]),
                "median_full_price": _clean(r["median_full_price"]),
                "competitive_index": _clean(r["competitive_idx"]),
            })
        return _ok({
            "area_filter":     area or "all",
            "unit_type_filter": unit_type or "all",
            "order":           order,
            "developers":      rows,
        })

    # ── get_price_by_unit_type ────────────────────────────────────────────────
    elif name == "get_price_by_unit_type":
        area = arguments.get("area", "")
        sub = _filter_area(DF, area) if area else DF
        
        grp = sub.groupby("unit_type").agg(
            listings=("price_per_m2", "count"),
            median_price_m2=("price_per_m2", "median")
        ).reset_index()
        grp = grp.sort_values("median_price_m2", ascending=False)
        
        rows = []
        for rank, (_, r) in enumerate(grp.iterrows(), 1):
            rows.append({
                "rank": rank,
                "unit_type": r["unit_type"],
                "median_price_m2": _clean(r["median_price_m2"]),
                "listings": int(r["listings"])
            })
            
        return _ok({
            "area_filter": area or "all",
            "unit_types": rows
        })

    # ── search_units ──────────────────────────────────────────────────────────
    elif name == "search_units":
        sub = DF.copy()

        if arguments.get("area"):         sub = _filter_area(sub, arguments["area"])
        if arguments.get("developer"):    sub = _filter_developer(sub, arguments["developer"])
        if arguments.get("unit_type"):    sub = _filter_unit_type(sub, arguments["unit_type"])
        if arguments.get("price_segment"):
            sub = sub[sub["price_segment"].str.lower() == arguments["price_segment"].lower()]
        if arguments.get("developer_tier"):
            sub = sub[sub["developer_tier"].str.lower() == arguments["developer_tier"].lower()]
        if arguments.get("coastal_only"):
            sub = sub[sub["is_coastal"]]
        if arguments.get("min_price_egp"): sub = sub[sub["full_price_egp"] >= arguments["min_price_egp"]]
        if arguments.get("max_price_egp"): sub = sub[sub["full_price_egp"] <= arguments["max_price_egp"]]
        if arguments.get("min_price_m2"):  sub = sub[sub["price_per_m2"]   >= arguments["min_price_m2"]]
        if arguments.get("max_price_m2"):  sub = sub[sub["price_per_m2"]   <= arguments["max_price_m2"]]
        if arguments.get("min_beds"):      sub = sub[sub["beds"]           >= arguments["min_beds"]]
        if arguments.get("max_beds"):      sub = sub[sub["beds"]           <= arguments["max_beds"]]
        if arguments.get("min_area_m2"):   sub = sub[sub["area_m2"]        >= arguments["min_area_m2"]]
        if arguments.get("max_area_m2"):   sub = sub[sub["area_m2"]        <= arguments["max_area_m2"]]
        if arguments.get("max_installment_years"):
            sub = sub[sub["installment_years"] <= arguments["max_installment_years"]]

        sort_col = arguments.get("sort_by", "price_per_m2")
        sort_asc = arguments.get("sort_asc", True)
        if sort_col in sub.columns:
            sub = sub.sort_values(sort_col, ascending=sort_asc)

        max_results = min(arguments.get("max_results", 10), 50)

        if sub.empty:
            return _ok({"matched": 0, "listings": [], "message": "No units matched the filters."})

        cols = ["developer", "project", "area", "unit_type", "area_m2",
                "beds", "baths", "full_price_egp", "price_per_m2",
                "installment_years", "monthly_installment_egp",
                "price_segment", "developer_tier", "is_coastal"]
        listings = []
        for _, r in sub.head(max_results).iterrows():
            listings.append({c: _clean(r[c]) for c in cols if c in r.index})

        return _ok({
            "matched":        len(sub),
            "returned":       len(listings),
            "price_per_m2_stats": _df_stats(sub, "price_per_m2"),
            "listings":       listings,
        })

    # ── installment_analysis ──────────────────────────────────────────────────
    elif name == "installment_analysis":
        group_by  = arguments.get("group_by", "developer")
        area      = arguments.get("area", "")
        unit_type = arguments.get("unit_type", "")
        developer = arguments.get("developer", "")
        min_list  = arguments.get("min_listings", 3)
        top_n     = min(arguments.get("top_n", 15), 30)

        sub = DF.copy()
        if area:      sub = _filter_area(sub, area)
        if unit_type: sub = _filter_unit_type(sub, unit_type)
        if developer: sub = _filter_developer(sub, developer)
        sub = sub[sub["installment_years"].notna()]

        valid_groups = {"developer", "unit_type", "area"}
        if group_by not in valid_groups:
            return _err(f"group_by must be one of: {sorted(valid_groups)}")

        grp = sub.groupby(group_by).agg(
            listings          =("installment_years",        "count"),
            median_inst_years =("installment_years",        "median"),
            max_inst_years    =("installment_years",        "max"),
            min_inst_years    =("installment_years",        "min"),
            median_monthly_egp=("monthly_installment_egp", "median"),
            median_burden     =("installment_burden_ratio", "median"),
        ).reset_index()
        grp = grp[grp["listings"] >= min_list].sort_values("median_inst_years", ascending=False).head(top_n)

        rows = []
        for _, r in grp.iterrows():
            rows.append({
                group_by:              r[group_by],
                "listings":            int(r["listings"]),
                "median_inst_years":   _clean(r["median_inst_years"]),
                "max_inst_years":      _clean(r["max_inst_years"]),
                "min_inst_years":      _clean(r["min_inst_years"]),
                "median_monthly_egp":  _clean(r["median_monthly_egp"]),
                "median_burden_ratio": _clean(r["median_burden"]),
            })

        return _ok({
            "group_by":       group_by,
            "filters":        {"area": area or None, "unit_type": unit_type or None, "developer": developer or None},
            "market_median_years": _clean(sub["installment_years"].median()),
            "results":        rows,
        })

    # ── developer_benchmark ───────────────────────────────────────────────────
    elif name == "developer_benchmark":
        developer = arguments.get("developer") or TARGET_DEVELOPER
        area      = arguments.get("area", "")
        unit_type = arguments.get("unit_type", "")

        target = _filter_developer(DF, developer)
        if target.empty:
            return _err(f"Developer '{developer}' not found. Use list_developers to browse.")
        target_names = sorted(target["developer"].unique().tolist())
        cmp = DF[~DF["developer"].isin(target_names)]

        if area:
            target = _filter_area(target, area)
            cmp    = _filter_area(cmp, area)
        if unit_type:
            target = _filter_unit_type(target, unit_type)
            cmp    = _filter_unit_type(cmp, unit_type)
        if target.empty:
            return _err(f"No listings for '{developer}' match the given filters.")

        t_pm2    = target["price_per_m2"].median()
        mkt_pm2  = cmp["price_per_m2"].median()
        prem_pct = round((t_pm2 / mkt_pm2 - 1) * 100, 1) if mkt_pm2 else None
        t_areas  = sorted(target["area"].dropna().unique().tolist())

        # Per-area breakdown
        area_breakdown = []
        for a in t_areas:
            t_a   = target[target["area_lc"] == a.lower()]
            mkt_a = cmp[cmp["area_lc"] == a.lower()]
            if t_a.empty or mkt_a.empty:
                continue
            a_t, a_m = t_a["price_per_m2"].median(), mkt_a["price_per_m2"].median()
            area_breakdown.append({
                "area":                   a,
                "target_listings":        len(t_a),
                "market_listings":        len(mkt_a),
                "target_median_price_m2": _clean(a_t),
                "market_median_price_m2": _clean(a_m),
                "premium_pct":            _clean(round((a_t / a_m - 1) * 100, 1)) if a_m else None,
            })

        # Area x unit-type detail (same comparison, finer grain)
        detail = []
        for (a, ut), t_sub in target.groupby(["area", "unit_type"]):
            m_sub = cmp[(cmp["area"] == a) & (cmp["unit_type"] == ut)]
            if m_sub.empty:
                continue
            tm, mm = t_sub["price_per_m2"].median(), m_sub["price_per_m2"].median()
            detail.append({
                "area": a,
                "unit_type": ut,
                "target_listings": len(t_sub),
                "target_median_price_m2": _clean(tm),
                "market_median_price_m2": _clean(mm),
                "premium_pct": _clean(round((tm / mm - 1) * 100, 1)),
                "target_median_inst_years": _clean(t_sub["installment_years"].median()),
                "market_median_inst_years": _clean(m_sub["installment_years"].median()),
            })

        # Mixes
        t_mix   = target["unit_type"].value_counts(normalize=True).mul(100).round(1).to_dict()
        mkt_mix = cmp["unit_type"].value_counts(normalize=True).mul(100).round(1).to_dict()
        t_seg   = target["price_segment"].value_counts(normalize=True).mul(100).round(1).to_dict()
        mkt_seg = cmp["price_segment"].value_counts(normalize=True).mul(100).round(1).to_dict()

        # Main competitors in the same areas
        cmp_in_areas = cmp[cmp["area_lc"].isin([a.lower() for a in t_areas])]
        top_comps = cmp_in_areas.groupby("developer")["price_per_m2"].agg(["median", "count"]) \
                                .rename(columns={"median": "median_price_m2", "count": "listings"}) \
                                .sort_values("listings", ascending=False).head(8)

        return _ok({
            "target": {
                "developer":               target_names,
                "listings":                len(target),
                "areas":                   t_areas,
                "median_price_m2":         _clean(t_pm2),
                "market_median_price_m2":  _clean(mkt_pm2),
                "price_premium_pct":       prem_pct,
                "price_per_m2_stats":      _df_stats(target, "price_per_m2"),
                "installment_yrs_stats":   _df_stats(target, "installment_years"),
                "unit_type_mix":           t_mix,
                "price_segment_mix":       t_seg,
                "competitive_index_stats": _df_stats(target, "competitive_index"),
            },
            "market": {
                "listings":              len(cmp),
                "median_price_m2":       _clean(mkt_pm2),
                "installment_yrs_stats": _df_stats(cmp, "installment_years"),
                "unit_type_mix":         mkt_mix,
                "price_segment_mix":     mkt_seg,
            },
            "area_breakdown": area_breakdown,
            "top_competitors_in_target_areas": [
                {"developer": d, "median_price_m2": _clean(r["median_price_m2"]), "listings": int(r["listings"])}
                for d, r in top_comps.iterrows()
            ],
            "area_unit_detail": sorted(detail, key=lambda r: (r["area"], -(r["premium_pct"] or 0))),
        })

    # ── generate_chart ────────────────────────────────────────────────────────
    elif name == "generate_chart":
        try:
            # Import here to avoid circular dependency at module load
            sys.path.insert(0, str(ROOT))
            from chart_generator import generate_chart
            
            chart_type = arguments.get("chart_type", "").lower()
            title = arguments.get("title", "Chart")
            data = arguments.get("data", {})
            xlabel = arguments.get("xlabel", None)
            ylabel = arguments.get("ylabel", None)
            
            if not chart_type or chart_type not in ["bar", "line"]:
                return _err(f"Invalid chart_type: {chart_type}. Use 'bar' or 'line'.")
            if not isinstance(data, dict):
                return _err("data must be a JSON object with 'labels' and 'values' or 'series' keys.")
            
            # Generate the interactive chart (returns HTML)
            html_content = generate_chart(
                chart_type=chart_type,
                title=title,
                data=data,
                xlabel=xlabel,
                ylabel=ylabel
            )
            
            # Return HTML directly embedded in the response
            return _ok({
                "success": True,
                "chart_type": chart_type,
                "title": title,
                "message": f"Interactive {chart_type} chart generated successfully",
                "html": html_content
            })
        except ValueError as e:
            return _err(f"Chart generation error: {str(e)}")
        except Exception as e:
            return _err(f"Unexpected error generating chart: {str(e)}")

    # ── generate_dashboard ────────────────────────────────────────────────────
    elif name == "generate_dashboard":
        try:
            sys.path.insert(0, str(ROOT))
            from dashboard_generator import generate_dashboard
            
            title = arguments.get("title", "OVERVIEW")
            overview_stats = arguments.get("overview_stats", [])
            price_comparison = arguments.get("price_comparison", {})
            installment_comparison = arguments.get("installment_comparison", [])
            
            html_content, dashboard_id = generate_dashboard(
                title=title,
                overview_stats=overview_stats,
                price_comparison=price_comparison,
                installment_comparison=installment_comparison,
                save_html=True
            )
            
            return _ok({
                "success": True,
                "title": title,
                "message": "Dashboard generated successfully",
                "html": html_content,
                "dashboard_file": f"{dashboard_id}.html"
            })
        except Exception as e:
            return _err(f"Dashboard generation error: {str(e)}")

    else:
        return _err(f"Unknown tool: {name}")


# ── Entry point ───────────────────────────────────────────────────────────────
def main():
    import argparse
    parser = argparse.ArgumentParser(description="Egyptian Real Estate MCP Server")
    parser.add_argument("--http", action="store_true", help="Run as HTTP SSE server")
    parser.add_argument("--port", type=int, default=8000, help="HTTP port (default 8000)")
    parser.add_argument("--host", default="127.0.0.1", help="HTTP bind address (use 0.0.0.0 in Docker)")
    args = parser.parse_args()

    if args.http:
        import uvicorn
        from starlette.applications import Starlette

        sse = SseServerTransport("/messages")

        async def asgi_app(scope, receive, send):
            if scope["type"] == "http":
                path = scope["path"]
                if path == "/sse":
                    async with sse.connect_sse(scope, receive, send) as streams:
                        await server.run(streams[0], streams[1], server.create_initialization_options())
                elif path == "/messages":
                    await sse.handle_post_message(scope, receive, send)
                else:
                    await send({"type": "http.response.start", "status": 404,
                                "headers": [(b"content-type", b"text/plain")]})
                    await send({"type": "http.response.body", "body": b"Not Found"})
            elif scope["type"] == "lifespan":
                while True:
                    message = await receive()
                    if message["type"] == "lifespan.startup":
                        await send({"type": "lifespan.startup.complete"})
                    elif message["type"] == "lifespan.shutdown":
                        await send({"type": "lifespan.shutdown.complete"})
                        return

        app = Starlette()
        app.mount("/", asgi_app)
        print(f"[MCP] Starting HTTP SSE server on {args.host}:{args.port}...", file=sys.stderr)
        uvicorn.run(app, host=args.host, port=args.port)
    else:
        async def run_stdio():
            async with stdio_server() as (read_stream, write_stream):
                await server.run(
                    read_stream,
                    write_stream,
                    server.create_initialization_options(),
                )
        
        asyncio.run(run_stdio())

if __name__ == "__main__":
    main()
