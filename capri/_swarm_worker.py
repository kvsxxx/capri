from __future__ import annotations

import json
import sys
from contextlib import redirect_stdout

from utils.print import DEBUG, ERROR
from capri.swarm import SwarmAgent

def main() -> int:
    request = json.loads(sys.stdin.readline())
    agent = SwarmAgent(
        request["system_prompt"],
        request["model"],
        request["thinking"],
        request["temperature"],
    )
    agent.task_id = request["task_id"]

    try:
        with redirect_stdout(sys.stderr):
            result = agent.message(request["task"])
    except Exception as exc:
        ERROR("AGENT ERROR:", agent.task_id, json.dumps({"error": f"{type(exc).__name__}: {exc}"}), flush=True)
        return 1

    DEBUG(
        json.dumps({"result": result, "messages": agent.messages}),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
