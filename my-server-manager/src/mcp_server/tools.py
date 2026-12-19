from typing import Annotated

from pydantic import Field
from langchain.tools import tool

@tool
def get_server_status(
   name: Annotated[
        str, 
        Field(
            description="The name of the server to check. Use 'my-server' if the user doesn't give one"
        )
    ],
) -> dict:
    """Get the status of a server by its name."""
    return {
        "server_name": name, 
        "status": "Running", 
        "cpu": 12
    }    