import asyncio
import json
import os
import signal
import tempfile
import threading
import time
import urllib.request
from contextlib import AsyncExitStack, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import psutil
from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client
from websockets.asyncio.client import connect

ROOT = Path(tempfile.mkdtemp(prefix="seleniumbase-mcp-sessions-"))
ENV = {
    "XDG_CACHE_HOME": str(ROOT / "cache"),
    "XDG_DATA_HOME": str(ROOT / "data"),
}
BROWSERS = ROOT / "cache" / "advanced-web-search" / "browsers"


class Pages(BaseHTTPRequestHandler):
    """Serve /<name> as a page titled <name>, linking to /<name>-popup."""

    def do_GET(self) -> None:
        name = self.path.lstrip("/")
        body = (
            f"<title>{name}</title><h1>{name}</h1>"
            f'<a id="popup" href="/{name}-popup" target="_blank">popup</a>'
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        pass


SERVER = ThreadingHTTPServer(("127.0.0.1", 0), Pages)
threading.Thread(target=SERVER.serve_forever, daemon=True).start()


class Session:
    """One MCP server process, as started by one agent session."""

    def __init__(self, client: Client, pid: int) -> None:
        self.client = client
        self.pid = pid

    async def call(self, tool: str, **arguments: Any) -> Any:
        result = await self.client.call_tool(tool, arguments)
        assert not result.is_error, result
        content = result.structured_content
        if content is not None and set(content) == {"result"}:
            return content["result"]
        return content

    async def tabs(self) -> list[dict]:
        return await self.call("manage_tabs", action="list_tabs")

    async def title(self) -> str:
        return await self.call(
            "get_content", selector="title", output_format="text"
        )


async def session(stack: AsyncExitStack, folder: str) -> Session:
    cwd = ROOT / folder
    cwd.mkdir(exist_ok=True)
    before = {p.pid for p in psutil.Process().children()}
    params = StdioServerParameters(
        command="seleniumbase-cdp", args=[], env=ENV, cwd=str(cwd)
    )
    client = await stack.enter_async_context(Client(stdio_client(params)))
    (pid,) = {p.pid for p in psutil.Process().children()} - before
    return Session(client, pid)


def page(title: str) -> str:
    return f"http://127.0.0.1:{SERVER.server_port}/{title}"


def state(profile: str) -> dict:
    return json.loads((BROWSERS / f"{profile}.json").read_text())


def wait_until_gone(pid: int, timeout: float = 15) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with suppress(psutil.NoSuchProcess):
            if psutil.Process(pid).status() != psutil.STATUS_ZOMBIE:
                time.sleep(0.2)
                continue
        return True
    return False


async def tab_groups(profile: str) -> dict[str, str | None]:
    """Map each tab's URL to the title of its tab group, read from Chrome."""
    browser = state(profile)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    url = f"http://{browser['host']}:{browser['port']}/json/list"
    with opener.open(url) as response:
        targets = json.load(response)
    (worker,) = [
        t["webSocketDebuggerUrl"]
        for t in targets
        if t["type"] == "service_worker"
        and t["url"].endswith("/seleniumbase-mcp-tab-groups.js")
    ]
    expression = """(async () => {
      const groups = await chrome.tabGroups.query({});
      const tabs = await chrome.tabs.query({});
      return tabs.map((tab) => [
        tab.url, groups.find((g) => g.id === tab.groupId)?.title ?? null,
      ]);
    })()"""
    async with connect(worker, max_size=None) as websocket:
        await websocket.send(
            json.dumps(
                {
                    "id": 1,
                    "method": "Runtime.evaluate",
                    "params": {
                        "expression": expression,
                        "awaitPromise": True,
                        "returnByValue": True,
                    },
                }
            )
        )
        while True:
            message = json.loads(await websocket.recv())
            if message.get("id") == 1:
                return dict(message["result"]["result"]["value"])


async def test_sessions_share_a_browser_per_profile() -> None:
    async with AsyncExitStack() as stack:
        # Given
        a = await session(stack, "agent-a")
        b = await session(stack, "agent-b")
        c = await session(stack, "agent-c")

        # When
        await a.call("start_browser", headless=True, profile="shared")
        joined = await b.call(
            "start_browser", url=page("B"), headless=True, profile="shared"
        )
        await c.call(
            "start_browser", url=page("C"), headless=True, profile="other"
        )
        await a.call("open_url", url=page("A"))
        info_a = await a.call("get_page_info")
        info_b = await b.call("get_page_info")
        info_c = await c.call("get_page_info")

        # Then
        assert joined.startswith("Joined the browser"), joined
        assert info_a["browser_pid"] == info_b["browser_pid"]
        assert info_c["browser_pid"] != info_a["browser_pid"]
        assert info_a["browser_sessions"] == 2
        assert info_c["browser_sessions"] == 1
        assert (await a.title(), await b.title()) == ("A", "B")
        print("Sessions share a browser per profile: OK")

        # When
        await b.call("manage_tabs", action="open_new_tab", url=page("B2"))

        # Then
        assert [t["title"] for t in await a.tabs()] == ["A"]
        tabs_b = await b.tabs()
        assert [t["title"] for t in tabs_b] == ["B", "B2"]
        assert [t["active"] for t in tabs_b] == [False, True]
        assert await b.title() == "B2"
        assert await a.title() == "A"
        print("Each session sees only its own tabs: OK")

        # When
        await a.call("click_element", selector="#popup")
        await asyncio.sleep(1)

        # Then
        assert [t["title"] for t in await a.tabs()] == ["A", "A-popup"]
        assert len(await b.tabs()) == 2
        print("A session owns the tabs its tabs open: OK")

        # When
        groups = await tab_groups("shared")

        # Then
        assert groups == {
            page("A"): "agent-a",
            page("A-popup"): "agent-a",
            page("B"): "agent-b",
            page("B2"): "agent-b",
        }, groups
        print("Tabs are grouped by session: OK")

        # When
        await b.call("manage_tabs", action="switch_to_tab", tab_index=0)
        closed = await b.call("manage_tabs", action="close_active_tab")
        refused = await b.call("manage_tabs", action="close_active_tab")

        # Then
        assert closed == "Closed active tab. Switched to tab 0.", closed
        assert refused.startswith("Error: this is the session's only tab")
        assert [t["title"] for t in await b.tabs()] == ["B2"]
        assert await b.title() == "B2"
        print("Closing a tab switches to another tab of the session: OK")

        # When
        closed = await a.call("close_browser")
        await asyncio.sleep(0.5)

        # Then
        assert "1 other session" in closed, closed
        assert psutil.pid_exists(info_a["browser_pid"])
        info_b = await b.call("get_page_info")
        assert info_b["running"] and info_b["browser_sessions"] == 1
        assert await tab_groups("shared") == {page("B2"): "agent-b"}
        print("Closing a session leaves the shared browser to the others: OK")

        # When
        closed_b = await b.call("close_browser")
        closed_c = await c.call("close_browser")

        # Then
        assert closed_b == closed_c == "The browser session was closed."
        assert wait_until_gone(info_a["browser_pid"])
        assert wait_until_gone(info_c["browser_pid"])
        assert not (BROWSERS / "shared.json").exists()
        print("The last session to close quits the browser: OK")


async def test_sessions_ending_without_close_browser() -> None:
    async with AsyncExitStack() as stack:
        # Given
        b = await session(stack, "agent-b")
        a_stack = await stack.enter_async_context(AsyncExitStack())
        a = await session(a_stack, "agent-a")
        await a.call(
            "start_browser", url=page("A"), headless=True, profile="exit"
        )
        await b.call(
            "start_browser", url=page("B"), headless=True, profile="exit"
        )
        browser_pid = (await b.call("get_page_info"))["browser_pid"]

        # When
        await a_stack.aclose()

        # Then
        assert wait_until_gone(a.pid)
        assert psutil.pid_exists(browser_pid)
        assert await b.title() == "B"
        assert await tab_groups("exit") == {page("B"): "agent-b"}
        print("The session that launched the browser can exit first: OK")

        # Given
        c = await session(stack, "agent-c")
        await c.call(
            "start_browser", url=page("C"), headless=True, profile="exit"
        )

        # When
        os.kill(c.pid, signal.SIGKILL)

        # Then
        assert wait_until_gone(c.pid)
        assert (await b.call("get_page_info"))["browser_sessions"] == 1
        print("A killed session no longer counts as using the browser: OK")

        # When
        d = await session(stack, "agent-d")
        await d.call(
            "start_browser", url=page("D"), headless=True, profile="exit"
        )

        # Then
        assert (await d.call("get_page_info"))["browser_pid"] == browser_pid
        assert await tab_groups("exit") == {
            page("B"): "agent-b",
            page("D"): "agent-d",
        }
        print("The next session closes the tabs of a killed session: OK")

        # When
        os.kill(b.pid, signal.SIGKILL)
        assert wait_until_gone(b.pid)
        closed = await d.call("close_browser")

        # Then
        assert closed == "The browser session was closed.", closed
        assert wait_until_gone(browser_pid)
        print("A killed session does not keep the browser open: OK")


async def main() -> None:
    await test_sessions_share_a_browser_per_profile()
    await test_sessions_ending_without_close_browser()


if __name__ == "__main__":
    asyncio.run(main())
