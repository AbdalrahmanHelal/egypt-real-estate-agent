"""
stdio <-> SSE bridge
====================
Lets a stdio-only MCP client (e.g. Claude Desktop) talk to this MCP server
running elsewhere over HTTP/SSE, so a whole team can share one server.

Set MCP_SERVER_URL, e.g. http://my-host:8000/sse, then point the client at:
  python mcp_server/remote_bridge.py
"""
import asyncio
import os
import sys
import anyio
from mcp.client.sse import sse_client
from mcp.server.stdio import stdio_server

async def run_bridge():
    server_url = os.getenv("MCP_SERVER_URL")
    if not server_url:
        sys.exit("Set MCP_SERVER_URL to the remote server's SSE endpoint, e.g. http://my-host:8000/sse")
    print(f"Connecting to remote MCP server at {server_url}...", file=sys.stderr)
    
    try:
        async with sse_client(server_url) as (read_sse, write_sse):
            print("Connected to remote server via SSE.", file=sys.stderr)
            async with stdio_server() as (read_stdio, write_stdio):
                print("Stdio bridge active. Forwarding messages...", file=sys.stderr)
                
                async def forward_stdio_to_sse():
                    try:
                        while True:
                            message = await read_stdio.receive()
                            await write_sse.send(message)
                    except anyio.EndOfStream:
                        pass
                    except Exception as e:
                        print(f"Stdio->SSE error: {e}", file=sys.stderr)
                
                async def forward_sse_to_stdio():
                    try:
                        while True:
                            message = await read_sse.receive()
                            await write_stdio.send(message)
                    except anyio.EndOfStream:
                        pass
                    except Exception as e:
                        print(f"SSE->Stdio error: {e}", file=sys.stderr)
                
                async with anyio.create_task_group() as tg:
                    tg.start_soon(forward_stdio_to_sse)
                    tg.start_soon(forward_sse_to_stdio)

    except Exception as e:
        import traceback
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)

if __name__ == "__main__":
    if sys.platform == 'win32':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    try:
        asyncio.run(run_bridge())
    except KeyboardInterrupt:
        pass
