import sys
from pathlib import Path

from langchain_mcp_adapters.client import MultiServerMCPClient

SERVER_FILE = Path(__file__).with_name("sysinfo_server.py")

mcp_client = MultiServerMCPClient({
    "sysinfo": {
        "transport": "stdio",
        "command": sys.executable,          # the same Python that runs us
        "args": [str(SERVER_FILE)],
    },
})
