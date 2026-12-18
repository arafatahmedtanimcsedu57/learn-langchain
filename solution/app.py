"""My Server Manager - Streamlit UI (stands in for the React client in the video)."""
import asyncio

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from langchain_core.messages import AIMessage, ToolMessage  # noqa: E402

from src.agent import agent  # noqa: E402
from src.canvas import canvas  # noqa: E402
from src.tools import SOURCES, read_data  # noqa: E402

TOOL_LABELS = {
    "read_server_data": "Reading your server data...",
    "add_widget": "Adding a widget...",
    "get_canvas": "Looking at your canvas...",
    "update_widget": "Updating a widget...",
    "move_widget": "Moving a widget...",
    "remove_widget": "Removing a widget...",
}
QUICK_QUESTIONS = ["What needs my attention?", "Show my CPU usage as a chart", "Show my disks"]


# ---------- data: widgets load their own data, no AI in between ----------
@st.cache_data(ttl=15, show_spinner=False)
def load(source: str) -> list[dict]:
    if source not in SOURCES:  # guardrail here too
        raise ValueError(f"Unknown source: {source}")
    return asyncio.run(read_data(source))


def apply_filter(rows: list[dict], flt: dict | None) -> list[dict]:
    if not flt:
        return rows
    return [r for r in rows if r.get(flt["field"]) == flt["equals"]]


# ---------- widget catalog: the prebuilt "Lego blocks" ----------
def metric_widget(w, rows):
    numbers = [(k, v) for k, v in rows[0].items() if isinstance(v, (int, float))][:4]
    for col, (k, v) in zip(st.columns(len(numbers) or 1), numbers):
        col.metric(k.replace("_", " "), v)


def status_widget(w, rows):
    for r in rows:
        bad = r.get("is_up") is False or r.get("status") in ("zombie", "stopped", "dead")
        label = r.get("name") or r.get("interface") or r.get("mount") or "Machine"
        st.write(("🔴 " if bad else "🟢 ") + str(label))


def table_widget(w, rows):
    st.dataframe(rows, width="stretch", hide_index=True)


def line_chart_widget(w, rows):
    st.line_chart(load("metrics"), x="time", y=["cpu", "memory"])


def gauge_widget(w, rows):
    for r in rows:
        if "percent" in r:
            label = r.get("mount") or r.get("name") or ""
            st.progress(min(r["percent"], 100) / 100, text=f"{label}  {r['percent']}%")


def timeline_widget(w, rows):
    timed = sorted((r for r in rows if r.get("started")), key=lambda r: r["started"], reverse=True)
    for r in timed:
        st.write(f"🕒 {r['started']} - {r.get('name', '')}")


WIDGETS = {
    "metric": metric_widget, "status": status_widget, "table": table_widget,
    "line_chart": line_chart_widget, "gauge": gauge_widget, "timeline": timeline_widget,
}


def render_widget(w: dict) -> None:
    with st.container(border=True):
        st.subheader(w["title"])
        try:
            rows = apply_filter(load(w["source"]), w.get("filter"))
        except Exception:
            st.error(f"Could not load {w['source']}")
            return
        if not rows:
            st.caption("Nothing to show")
            return
        WIDGETS[w["type"]](w, rows)


# ---------- the agent, streamed ----------
async def run_agent(messages: list[dict], status, text_box) -> str:
    answer = ""
    async for chunk, _meta in agent.astream({"messages": messages}, stream_mode="messages"):
        tool_chunks = getattr(chunk, "tool_call_chunks", None) or []
        tool_name = tool_chunks[0].get("name") if tool_chunks else None
        if tool_name:
            status.info(TOOL_LABELS.get(tool_name, f"Running {tool_name}..."))
        if isinstance(chunk, AIMessage) and chunk.text:
            answer += chunk.text
            text_box.markdown(answer)
        if isinstance(chunk, ToolMessage):
            pass  # a tool finished; the canvas gets redrawn after the run
    status.empty()
    return answer


# ---------- page ----------
st.set_page_config(page_title="My Server Manager", layout="wide")
st.title("My Server Manager")

if "messages" not in st.session_state:
    st.session_state.messages = []

canvas_col, chat_col = st.columns([2, 1])

with canvas_col:
    if not canvas["widgets"]:
        st.caption("Your canvas is empty. Ask something in the chat.")
    for widget in canvas["widgets"]:
        render_widget(widget)

with chat_col:
    for m in st.session_state.messages:
        st.chat_message(m["role"]).write(m["content"])
    for q in QUICK_QUESTIONS:
        if st.button(q, width="stretch"):
            st.session_state.pending = q

prompt = st.chat_input("Ask about your server...") or st.session_state.pop("pending", None)
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with chat_col:
        st.chat_message("user").write(prompt)
        with st.chat_message("assistant"):
            status, text_box = st.empty(), st.empty()
            answer = asyncio.run(run_agent(st.session_state.messages, status, text_box))
    st.session_state.messages.append({"role": "assistant", "content": answer})
    st.rerun()  # redraw the canvas with the new widgets
