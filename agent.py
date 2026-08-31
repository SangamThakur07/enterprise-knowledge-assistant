"""
Stage 2 — HR Agent (LangGraph + Groq tool-calling)
====================================================
This is the real thing: the LLM itself decides which tool to call
(or whether to answer directly), based on understanding the question -
not keyword matching like our toy_agent.py demo.

How it works (the LangGraph pattern):
  1. "agent" node: sends the conversation + tool definitions to the LLM.
     The LLM either replies with a normal answer, OR replies asking to
     call one of our tools.
  2. If it asked for a tool call -> "tools" node: we actually RUN that
     Python function, and feed the result back into the conversation.
  3. Back to "agent" node: now the LLM sees the tool's result and can
     give a final, grounded answer.
  4. If no tool call was requested -> END (the LLM answered directly).

This loop (agent -> tools -> agent -> ... -> END) is exactly what
"agent orchestration" means in practice.

Run:
  python agent.py
"""

import os
import json
from groq import Groq
from langgraph.graph import StateGraph, END
from typing import TypedDict, Annotated
import operator

from tool_calculator import calculate_remaining_leave
from tool_policy_lookup import lookup_policy


# ---------------------------------------------------------------------------
# TOOL DEFINITIONS - describing our Python functions so the LLM can "see" them
# ---------------------------------------------------------------------------
TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "calculate_remaining_leave",
            "description": "Calculates an employee's remaining annual leave days, given their role and how many days they've already taken. Use this for any question involving leave DAYS REMAINING or CALCULATIONS.",
            "parameters": {
                "type": "object",
                "properties": {
                    "role": {"type": "string", "description": "The employee's job role, e.g. 'Team Lead', 'Software Engineer'"},
                    "days_taken": {"type": "integer", "description": "Number of leave days already taken this year"},
                },
                "required": ["role", "days_taken"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_policy",
            "description": "Searches company HR/expense policy documents to answer general policy questions (e.g. rules, allowances, procedures). Use this for POLICY questions, not calculations.",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "The policy question to search for"},
                },
                "required": ["question"],
            },
        },
    },
]

AVAILABLE_TOOLS = {
    "calculate_remaining_leave": calculate_remaining_leave,
    "lookup_policy": lookup_policy,
}


# ---------------------------------------------------------------------------
# LANGGRAPH STATE - what gets passed between nodes
# ---------------------------------------------------------------------------
class AgentState(TypedDict):
    messages: Annotated[list, operator.add]  # conversation history, grows over time


# ---------------------------------------------------------------------------
# NODE 1: the agent itself - decides what to do next
# ---------------------------------------------------------------------------
def agent_node(state: AgentState):
    client = Groq(api_key=os.environ["GROQ_API_KEY"])

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=state["messages"],
        tools=TOOLS_SCHEMA,
        tool_choice="auto",  # let the LLM decide: answer directly, or call a tool
    )

    message = response.choices[0].message

    # convert to a plain dict so it's easy to pass around in our state
    msg_dict = {"role": "assistant", "content": message.content or ""}
    if message.tool_calls:
        msg_dict["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {"name": tc.function.name, "arguments": tc.function.arguments},
            }
            for tc in message.tool_calls
        ]

    return {"messages": [msg_dict]}


# ---------------------------------------------------------------------------
# NODE 2: tools - actually execute whichever tool the agent requested
# ---------------------------------------------------------------------------
def tools_node(state: AgentState):
    last_message = state["messages"][-1]
    tool_results = []

    for tool_call in last_message["tool_calls"]:
        tool_name = tool_call["function"]["name"]

        try:
            tool_args = json.loads(tool_call["function"]["arguments"])
            print(f"  [agent decided to call: {tool_name}({tool_args})]")

            if tool_name not in AVAILABLE_TOOLS:
                raise ValueError(f"Unknown tool: {tool_name}")

            tool_function = AVAILABLE_TOOLS[tool_name]
            result = tool_function(**tool_args)

        except Exception as e:
            # If the LLM sends a malformed tool call (bad JSON, unknown
            # tool name, etc), don't crash the whole program - feed the
            # error back as the tool's "result" so the agent can recover
            # and either retry correctly or just answer with what it has.
            result = f"Tool call failed: {e}. Please answer using information already gathered."

        tool_results.append({
            "role": "tool",
            "tool_call_id": tool_call["id"],
            "content": str(result),
        })

    return {"messages": tool_results}


# ---------------------------------------------------------------------------
# ROUTING: after the agent node, do we need to run a tool, or are we done?
# ---------------------------------------------------------------------------
def should_continue(state: AgentState):
    last_message = state["messages"][-1]
    if last_message.get("tool_calls"):
        return "tools"
    return END


# ---------------------------------------------------------------------------
# BUILD THE GRAPH
# ---------------------------------------------------------------------------
def build_agent():
    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_node)

    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")  # after running a tool, go back to the agent for a final answer

    return graph.compile()


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are an HR assistant. Use the available tools when a question requires "
    "policy lookup or leave calculations. Answer directly only for greetings or "
    "general chat. IMPORTANT: call lookup_policy AT MOST ONCE per question - "
    "it already returns multiple relevant excerpts, so do not re-call it with "
    "reworded queries. Use what it returns to give a clear, complete final answer."
)

# Hard safety cap: even with the improved prompt above, an LLM can still
# misbehave (models aren't 100% reliable at following instructions). This
# limits the agent<->tools loop to a fixed number of steps so it can never
# spiral into an expensive or crashing infinite loop - a real production
# safeguard, not just a demo nicety.
MAX_STEPS = 6


import re

# Only matches "From X:" or "[Source: X]" at the START of a line - this
# matters because policy text itself can legitimately contain the word
# "From" (e.g. "Work From Home Policy"), which would otherwise get
# mistaken for a citation marker and swallow a huge chunk of real text.
_SOURCE_PATTERN = re.compile(
    r'^\[Source:\s*([\w\-.]+)\]|^From\s+([\w\-.]+):',
    re.MULTILINE
)

def _extract_sources(messages):
    """
    Scans through the tool results in this conversation and pulls out
    which documents were actually cited (looking for our tools'
    "[Source: X]" / "From X:" markers), deduplicated and in order seen.
    This is what lets us tell the user WHICH documents actually
    contributed to the answer, not just that some lookup happened.
    """
    sources = []
    for msg in messages:
        if msg.get("role") == "tool":
            content = msg.get("content", "")
            for match in _SOURCE_PATTERN.finditer(content):
                source = (match.group(1) or match.group(2)).strip()
                if source and source not in sources:
                    sources.append(source)
    return sources


def ask_agent(agent, question):
    """
    Runs one question through the agent and returns a dict with the
    final answer text AND the list of sources actually used - shared
    by both the CLI (main()) and the FastAPI backend (api.py), so the
    two front doors behave identically.
    """
    initial_state = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]
    }

    try:
        final_state = agent.invoke(initial_state, config={"recursion_limit": MAX_STEPS})
        final_answer = final_state["messages"][-1]["content"]
        sources = _extract_sources(final_state["messages"])
        return {"answer": final_answer, "sources": sources}

    except Exception as e:
        # Two known failure modes, both real and both worth handling
        # gracefully instead of crashing the whole request:
        #   1. The agent hit MAX_STEPS without settling on an answer
        #   2. Groq's model occasionally returns a malformed/truncated
        #      tool call it can't complete (a real, observed LLM
        #      reliability issue, not a bug in our code)
        error_text = str(e).lower()
        if "recursion_limit" in error_text or "graphrecursionerror" in error_text:
            answer = ("I wasn't able to settle on a confident answer for that question "
                       "- it may have been ambiguous. Could you rephrase it?")
        elif "tool_use_failed" in error_text or "bad_request" in error_text or "400" in error_text:
            answer = ("I ran into an issue while looking that up. Please try asking "
                       "again, possibly with simpler phrasing.")
        else:
            answer = f"Something went wrong while processing your question: {e}"

        return {"answer": answer, "sources": []}


def main():
    agent = build_agent()

    print("HR Agent ready. Ask a question (or 'quit' to exit).")
    while True:
        user_input = input("\nYour question: ").strip()
        if user_input.lower() in ("quit", "exit"):
            break
        if not user_input:
            continue

        try:
            result = ask_agent(agent, user_input)
            print(f"\n--- Answer ---\n{result['answer']}")
            if result["sources"]:
                print(f"Sources: {', '.join(result['sources'])}")
        except Exception as e:
            if "recursion_limit" in str(e).lower():
                print(f"\n(Agent hit its step limit ({MAX_STEPS}) without settling on an answer. "
                      f"This usually means the question was ambiguous or a tool kept getting re-called.)")
            else:
                print(f"\n(Error: {e})")


if __name__ == "__main__":
    main()
