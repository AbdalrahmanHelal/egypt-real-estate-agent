"""
Hybrid AI agent
===============
One tool-calling loop over two kinds of retrieval:
 1. ChromaDB semantic search, for fuzzy questions ("cheap chalets by the sea")
 2. MCP tools, for exact numbers (stats, rankings, benchmarks, charts)

The model decides which to call; every number in an answer comes from a tool result.

Usage:
  python agent.py          # terminal chat
  python app.py            # web UI
"""

import sys
import os
import json
import asyncio
from dotenv import load_dotenv
from mcp import ClientSession
from mcp.client.sse import sse_client

load_dotenv()

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

# Local mode: import the MCP tool handlers directly (no separate process needed)
sys.path.append(os.path.join(ROOT, "mcp_server"))
import server as mcp_server

import chromadb
from openai import AsyncOpenAI

# MCP Remote Config
MCP_SERVER_URL = os.getenv("MCP_SERVER_URL")

# Global storage for charts generated in current session
_chart_htmls = {}

# ── 1. Initialize Clients ──────────────────────────────────────────────────────
# Initialize OpenAI (automatically picks up OPENAI_API_KEY from environment)
openai_client = AsyncOpenAI()

# Initialize ChromaDB for RAG
try:
    chroma_client = chromadb.PersistentClient(path=os.path.join(ROOT, "chroma_db"))
    collection = chroma_client.get_collection(name="real_estate_egypt")
except Exception as e:
    print(f"ChromaDB not available ({e}). Run pipeline/index_rag.py to enable semantic search.")
    collection = None

# ── 2. Define Tools for OpenAI ─────────────────────────────────────────────────
async def get_openai_tools():
    """Dynamically combine ChromaDB tool with MCP tools."""
    tools = []
    
    # 2.A - RAG Tool (ChromaDB)
    if collection:
        tools.append({
            "type": "function",
            "function": {
                "name": "semantic_search",
                "description": "Perform a semantic/fuzzy natural language search over the real estate vector database. Use this when the user asks broad, descriptive questions (e.g., 'cheap coastal chalets', 'apartments near the sea', 'villas with long payment plans').",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "The natural language search query."
                        },
                        "top_k": {
                            "type": "integer",
                            "description": "Number of results to return (default 2, max 5)."
                        },
                        "area": {
                            "type": "string",
                            "description": "Optional area to filter the semantic search down to (e.g., 'new-cairo', 'ain-sokhna')."
                        },
                        "unit_type": {
                            "type": "string",
                            "description": "Optional unit type filter to narrow search (e.g., 'Chalet', 'Villa', 'Apartment')."
                        }
                    },
                    "required": ["query"]
                }
            }
        })
    
    # 2.B - Exact Data Tools (MCP)
    mcp_tools = await mcp_server.list_tools()
    for t in mcp_tools:
        tools.append({
            "type": "function",
            "function": {
                "name": t.name,
                "description": f"[Structured Database Tool] {t.description}",
                "parameters": t.inputSchema
            }
        })
        
    return tools

# ── 3. Tool Execution Router ───────────────────────────────────────────────────
async def execute_tool(name: str, arguments: dict, **kwargs):
    """Routes the OpenAI function call to the appropriate engine."""
    if name == "semantic_search":
        print(f"    [Agent Action] [Vector DB] Querying for: '{arguments['query']}'")
        
        # Build ChromaDB metadata filter
        where_filter = {}
        if arguments.get("area"):
            where_filter["area"] = arguments["area"].lower().strip()
        if arguments.get("unit_type"):
            if "unit_type" in where_filter: # Chroma only supports top level keys or complex ANDs.
                pass
            where_filter["unit_type"] = arguments["unit_type"].capitalize().strip()
            
        # If there are multiple filters, Chroma requires $and operator
        if len(where_filter) > 1:
            where_clause = {"$and": [{k: v} for k, v in where_filter.items()]}
        elif len(where_filter) == 1:
            where_clause = where_filter
        else:
            where_clause = None

        res = collection.query(
            query_texts=[arguments["query"]],
            n_results=min(arguments.get("top_k", 2), 5),
            where=where_clause
        )
        
        matches = []
        for doc, dist, meta in zip(res["documents"][0], res["distances"][0], res["metadatas"][0]):
            matches.append({
                "text": doc,
                "metadata": meta,
                "relevance_distance": round(dist, 3)
            })
        return json.dumps({"semantic_matches": matches}, ensure_ascii=False)
    
    # Handle MCP Tools
    else:
        print(f"    [Agent Action] [MCP Tool] Executing: {name}({arguments})")
        try:
            # If a session was passed (Remote Mode)
            if kwargs.get("mcp_session"):
                mcp_result = await kwargs["mcp_session"].call_tool(name, arguments)
                tool_result = mcp_result.content[0].text
            else:
                # Local direct mode
                mcp_result = await mcp_server.call_tool(name, arguments)
                tool_result = mcp_result[0].text
            
            # Special handling for charts/dashboards: extract and store HTML
            if name in ("generate_chart", "generate_dashboard"):
                try:
                    result_data = json.loads(tool_result)
                    if "html" in result_data:
                        chart_id = f"chart_{len(_chart_htmls)}"
                        
                        if name == "generate_dashboard" and "dashboard_file" in result_data:
                            # Use iframe to bypass Gradio's HTML sanitizer
                            dashboard_file = result_data["dashboard_file"]
                            iframe_html = (
                                f'<iframe src="/generated_charts/{dashboard_file}" '
                                f'style="width:100%; height:680px; border:none; border-radius:12px;" '
                                f'frameborder="0" scrolling="auto"></iframe>'
                            )
                            _chart_htmls[chart_id] = iframe_html
                        else:
                            # Regular chart — store raw HTML
                            _chart_htmls[chart_id] = result_data["html"]
                        
                        return json.dumps({
                            "success": True,
                            "chart_id": chart_id,
                            "title": result_data.get("title", "Chart"),
                            "message": result_data.get("message", "Generated successfully")
                        }, ensure_ascii=False)
                except json.JSONDecodeError:
                    pass
            
            return tool_result
        except Exception as e:
            return json.dumps({"error": str(e)})

# ── 4. Main Conversational Loop ────────────────────────────────────────────────
SYSTEM_PROMPT = f"""You are an Egyptian real-estate analytics assistant.
You have two kinds of tools:
1. 'semantic_search' (vector RAG): for descriptive, fuzzy questions (e.g. "affordable homes by the sea").
2. Structured MCP tools ('compare_prices', 'search_units', 'query_by_area', 'developer_benchmark', ...): for exact
   stats, aggregations, filtering, rankings and benchmarks.
3. 'generate_chart': bar or line chart. Returns a chart_id you MUST reference in your answer.
4. 'generate_dashboard': a full competitive comparison dashboard. Use it when the user asks for a dashboard or a
   comprehensive comparison of one developer against its competitors. Returns a chart_id you MUST reference.

CHART / DASHBOARD EMBEDDING RULES:
- The tool response includes a "chart_id" (e.g. "chart_0").
- Put it in your answer by writing exactly: <chart id="chart_0" /> (with the real id).
- This line comes FIRST, before any table or explanation.
- Do not replace the chart with your own markdown table.
- Then give 3-5 key insights about what it shows. Supporting tables are optional.

Strategies:
- Unit categories: 'residential', 'coastal', 'commercial' and 'land' are accepted as unit_type filters and expand
  to the matching unit types.
- Price/m2 rankings: by developer or area use 'top_developers' or 'get_price_stats'; by unit type use
  'get_price_by_unit_type'. Never use 'installment_analysis' for price rankings.
- Benchmarks: when the user asks how a developer compares to the market or to competitors, call
  'developer_benchmark' with that developer. If they don't name one, the default target is
  '{mcp_server.TARGET_DEVELOPER}'.
- Charts are mandatory for comparisons, benchmarks, rankings (top N) and breakdowns, or when asked.
  For a broad benchmark, call 'generate_dashboard' with data from 'developer_benchmark' and 'installment_analysis'.
- If an area returns nothing, check the exact slug with 'list_areas' and retry, or widen the filters with 'search_units'.
- Always fetch data before answering. Never guess counts, prices or shares.
"""

def _embed_charts_in_response(response_text: str) -> tuple:
    """
    Return both the response and the charts dict.
    If charts were generated but not referenced in response, prepend them.
    """
    # Check if there are unreferenced charts
    if _chart_htmls:
        # Check if response contains any chart references
        import re
        if not re.search(r'<chart\s+id="[^"]+"\s*/?>', response_text):
            # No chart references found, but charts were generated
            # Prepend all generated charts to the response
            chart_tags = ""
            for chart_id in sorted(_chart_htmls.keys()):
                chart_tags += f'<chart id="{chart_id}" />\n'
            response_text = chart_tags + "\n" + response_text
    
    return response_text, dict(_chart_htmls)

async def process_turn(user_input: str, messages: list):
    """
    Processes a single turn of conversation, bridging user input, tools, and OpenAI.
    Yields dictionary states to allow UI updates:
    {"logs": list[str], "response": str, "done": bool}
    """
    global _chart_htmls
    _chart_htmls.clear()  # Clear charts from previous turns
    
    try:
        if MCP_SERVER_URL:
            async with sse_client(MCP_SERVER_URL) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    async for chunk in _process_turn_with_session(user_input, messages, session):
                        yield chunk
        else:
            async for chunk in _process_turn_with_session(user_input, messages, None):
                yield chunk
    except Exception as e:
        import traceback
        err_msg = traceback.format_exc()
        yield {"logs": [f"System Error: {str(e)}"], "response": f"🚨 **Error:**\n```\n{err_msg}\n```", "done": True}

async def _process_turn_with_session(user_input: str, messages: list, mcp_session: ClientSession = None):
    """Internal logic for processing a turn with an optional MCP session."""
    
    # Refresh tools (if remote, list them via session)
    if mcp_session:
        mcp_tools = (await mcp_session.list_tools()).tools
        tools = []
        # Re-add semantic search (hardcoded in agent)
        if collection:
            tools.append({
                "type": "function",
                "function": {
                    "name": "semantic_search",
                    "description": "Perform a semantic/fuzzy natural language search over the real estate vector database. Use this when the user asks broad, descriptive questions (e.g., 'cheap coastal chalets', 'apartments near the sea', 'villas with long payment plans').",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "The natural language search query."},
                            "top_k": {"type": "integer", "description": "Number of results to return (default 2, max 5)."},
                            "area": {"type": "string", "description": "Optional area to filter."},
                            "unit_type": {"type": "string", "description": "Optional unit type filter."}
                        },
                        "required": ["query"]
                    }
                }
            })
        for t in mcp_tools:
            tools.append({
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": f"[Structured Database Tool] {t.description}",
                    "parameters": t.inputSchema
                }
            })
    else:
        tools = await get_openai_tools()

    messages.append({"role": "user", "content": user_input})
    
    logs = []
    while True:
        response = await openai_client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
            tool_choice="auto"
        )
        
        response_msg = response.choices[0].message
        messages.append(response_msg)
        
        if not response_msg.tool_calls:
            # Embed any charts in the final response
            final_response, charts = _embed_charts_in_response(response_msg.content)
            yield {"logs": logs, "response": final_response, "done": True, "charts": charts}
            break
        
        for tool_call in response_msg.tool_calls:
            fn_name = tool_call.function.name
            args = json.loads(tool_call.function.arguments)
            logs.append(f"⚙️ Executing tool: `{fn_name}`\nArguments: `{json.dumps(args)}`")
            
            yield {"logs": logs, "response": "Gathering data... please wait.", "done": False, "charts": {}}
            
            tool_result = await execute_tool(fn_name, args, mcp_session=mcp_session)
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "name": fn_name,
                "content": tool_result
            })

async def chat_loop():
    print("=" * 60)
    print(" [AI] Egyptian Real Estate Agent Initialized (OpenAI + RAG + MCP)")
    print("=" * 60)
    print("Type 'quit' or 'exit' to terminate.\n")

    tools = await get_openai_tools()
    
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    while True:
        try:
            user_input = input("\nYou: ")
            if user_input.lower() in ("quit", "exit", "q"):
                break
            if not user_input.strip():
                continue
            
            messages.append({"role": "user", "content": user_input})
            
            while True:
                response = await openai_client.chat.completions.create(
                    model=MODEL,
                    messages=messages,
                    tools=tools,
                    tool_choice="auto"
                )
                
                response_msg = response.choices[0].message
                messages.append(response_msg)
                
                # If the model didn't call any tools, it's a final conversational response
                if not response_msg.tool_calls:
                    print(f"\nAI: {response_msg.content}")
                    break
                
                # Execute tool calls
                for tool_call in response_msg.tool_calls:
                    fn_name = tool_call.function.name
                    args = json.loads(tool_call.function.arguments)
                    
                    tool_result = await execute_tool(fn_name, args)
                    
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "name": fn_name,
                        "content": tool_result
                    })
                    
        except EOFError:
            break
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"\n[Error] {e}")

if __name__ == "__main__":
    # Ensure Windows compatibility
    if sys.platform == 'win32':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(chat_loop())
