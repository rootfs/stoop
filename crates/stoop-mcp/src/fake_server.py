# A minimal stdio MCP server for tests: newline-delimited JSON-RPC.
import json, os, sys

TOOLS = [
    {"name": "read_deck", "description": "Read\n  the deck.", "inputSchema": {"type": "object", "properties": {}},
     "annotations": {"readOnlyHint": True}},
    {"name": "add_slide", "description": "Add a slide.",
     "inputSchema": {"type": "object", "properties": {"title": {"type": "string"}, "layout": {"type": "string"}},
                     "required": ["title"]},
     "annotations": {"openWorldHint": False}},
    {"name": "env", "description": "Environment variable names.", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "fail", "description": "Always fails.", "inputSchema": {"type": "object", "properties": {}},
     "annotations": {"destructiveHint": True}},
    {"name": "roots", "description": "The client's roots.",
     "inputSchema": {"type": "object", "properties": {"filePath": {"type": "string"}}}},
    {"name": "shell", "description": "Run anything.", "inputSchema": {"type": "object", "properties": {}}},
]

def reply(i, result):
    sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": i, "result": result}) + "\n")
    sys.stdout.flush()

client_roots = False
for line in sys.stdin:
    m = json.loads(line)
    method, i = m.get("method"), m.get("id")
    if i is None:
        continue
    if method == "initialize":
        client_roots = "roots" in m["params"]["capabilities"]
        reply(i, {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}},
                  "serverInfo": {"name": "fake", "version": "0"}})
    elif method == "tools/list":
        reply(i, {"tools": TOOLS})
    elif method == "tools/call":
        name, args = m["params"]["name"], m["params"].get("arguments") or {}
        if name == "read_deck":
            reply(i, {"content": [{"type": "text", "text": "2 slides"}]})
        elif name == "add_slide":
            reply(i, {"content": [{"type": "text", "text": "added " + args["title"]}]})
        elif name == "roots":
            uris = []
            if client_roots:
                sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": "r1", "method": "roots/list"}) + "\n")
                sys.stdout.flush()
                for l2 in sys.stdin:
                    r = json.loads(l2)
                    if r.get("id") == "r1":
                        uris = [x["uri"] for x in r["result"]["roots"]]
                        break
            reply(i, {"content": [{"type": "text", "text": ",".join(uris) or "none"}]})
        elif name == "env":
            reply(i, {"content": [{"type": "text", "text": ",".join(sorted(os.environ))}]})
        else:
            reply(i, {"content": [{"type": "text", "text": "no"}], "isError": True})
    else:
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": i, "error": {"code": -32601, "message": "nope"}}) + "\n")
        sys.stdout.flush()
