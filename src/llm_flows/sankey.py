import json
import re
from typing import Callable

import pandas as pd
import plotly.graph_objects as go
import torch


def build_sankey_prompt(summary: str) -> str:
    return f"""You are a telecom support analyst. Read the summary below. Extract the flow of keywords from client request to final state.

Output JSON only. No text outside JSON.

JSON schema:
{{
  "conversation_id": "<string>",
  "client_request_keywords": ["<string>", ...],
  "agent_processing_keywords": ["<string>", ...],
  "resolved_keywords": ["<string>", ...],
  "cancelled_keywords": ["<string>", ...]
}}

Rules:
- Use ASD-STE100 Simplified Technical English. Use short sentences. Use approved technical nouns.
- client_request_keywords: List each distinct problem the client reported first. Use one keyword per problem. Examples: "dropped calls", "poor reception", "data connectivity", "slow data", "no service", "billing error", "account PIN".
- agent_processing_keywords: List each action the agent took or offered. Use one keyword per action. Examples: "identity verification", "network status check", "software update", "network mode switch", "network settings reset", "network booster", "data boost", "bill discount", "escalation to engineering", "transfer to support line".
- resolved_keywords: List the client request keywords that the agent resolved or addressed in this conversation.
- cancelled_keywords: List the client request keywords that the agent did not resolve in this conversation.
- Every item in client_request_keywords must appear in exactly one of resolved_keywords or cancelled_keywords.
- Use lowercase. Use the same wording in all lists.
- If the conversation ended without a clear resolution, put the unresolved keywords in cancelled_keywords.

Example input:
Client initial request: Client reported dropped calls and slow data on an iPhone 12 Pro in downtown Los Angeles.
Agent response: Agent verified identity. Agent checked network status. Agent found a network outage. Agent escalated to engineering. Agent offered a data boost.
Resolution: Client accepted the data boost. Network issue remained open.

Example output:
{{
  "conversation_id": "98a6dbc997614ceb8e0734dda38b2524",
  "client_request_keywords": ["dropped calls", "slow data"],
  "agent_processing_keywords": ["identity verification", "network status check", "escalation to engineering", "data boost"],
  "resolved_keywords": ["slow data"],
  "cancelled_keywords": ["dropped calls"]
}}

Conversation summary:
{summary}

JSON:"""


def build_sankey_prompt_from_agent_replies(summary: str) -> str:
    return f"""You are a telecom support analyst. Read the summary below. Extract the flow of keywords from the initial customer request to the final state.

Output JSON only. No text outside JSON.

JSON schema:
{{
  "conversation_id": "<string>",
  "customer_intent_keywords": ["<string>", ...],
  "domain_keywords": ["<string>", ...],
  "agent_processing_keywords": ["<string>", ...],
  "resolved_keywords": ["<string>", ...],
  "cancelled_keywords": ["<string>", ...]
}}

Rules:
- Use ASD-STE100 Simplified Technical English. Use short sentences. Use approved technical nouns. Use one term for one item.
- customer_intent_keywords: List the customer goal terms from the summary. Give 3 to 6 terms. Examples: "restore service", "change plan", "block number", "get refund".
- domain_keywords: List the domain terms from the summary. Give 3 to 8 terms. Include service, device, fault, and network element terms. Examples: "VoLTE", "ONT", "no data", "HLR".
- agent_processing_keywords: List each action the agent took or offered. Use one keyword per action. Examples: "identity verification", "network status check", "software update", "network mode switch", "network settings reset", "data boost", "bill discount", "escalation to engineering", "transfer to support line".
- resolved_keywords: List the customer_intent_keywords that the agent resolved or addressed in this summary.
- cancelled_keywords: List the customer_intent_keywords that the agent did not resolve in this summary.
- Every item in customer_intent_keywords must appear in exactly one of resolved_keywords or cancelled_keywords.
- Use lowercase. Use the same wording in all lists.
- If the summary says "not stated" or "not discussed", do not add that section to any list.
- If the summary gives no clear resolution, put the unresolved intent keywords in cancelled_keywords.

Example input:
Summary:
1. Initial request: Customer reported slow data.
2. Agent response: Agent verified identity. Agent checked network status. Agent found a network outage. Agent escalated to engineering. Agent offered a data boost.
3. Resolution: Customer accepted the data boost. Network issue remained open.

Example output:
{{
  "conversation_id": "98a6dbc997614ceb8e0734dda38b2524",
  "customer_intent_keywords": ["restore service", "fix slow data"],
  "domain_keywords": ["data", "network outage", "network element"],
  "agent_processing_keywords": ["identity verification", "network status check", "escalation to engineering", "data boost"],
  "resolved_keywords": ["fix slow data"],
  "cancelled_keywords": ["restore service"]
}}

Conversation summary:
{summary}

JSON:"""


def summarize_to_sankey(model, tokenizer, conversation_id: str, summary: str, prompt_constructor: Callable) -> dict:
    prompt = prompt_constructor(summary)

    messages = [
        {"role": "system", "content": "You are TelecomGPT-R1. Output JSON only. Follow ASD-STE100 rules."},
        {"role": "user", "content": prompt},
    ]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer([text], return_tensors="pt").to(model.device)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    raw = tokenizer.decode(out[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    raw = re.sub(r"```json|```", "", raw).strip()

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        data = {
            "conversation_id": conversation_id,
            "client_request_keywords": [],
            "agent_processing_keywords": [],
            "resolved_keywords": [],
            "cancelled_keywords": [],
            "parse_error": True,
            "raw": raw,
        }
    data["conversation_id"] = conversation_id
    return data





def build_sankey_flows(sankey_records: list[dict]) -> pd.DataFrame:
    rows = []
    for rec in sankey_records:
        cid = rec["conversation_id"]

        # Client initial request -> keyword
        for kw in rec.get("client_request_keywords", []):
            rows.append({"source": "Client initial request",
                         "target": kw,
                         "keyword": kw,
                         "conversation_id": cid})

        # keyword -> Resolution / Cancelled
        for kw in rec.get("resolved_keywords", []):
            rows.append({"source": kw,
                         "target": "Resolved",
                         "keyword": kw,
                         "conversation_id": cid})

        for kw in rec.get("cancelled_keywords", []):
            rows.append({"source": kw,
                         "target": "Cancelled",
                         "keyword": kw,
                         "conversation_id": cid})

    flows = pd.DataFrame(rows)
    if flows.empty:
        return flows

    agg = (
        flows.groupby(["source", "target", "keyword"])
        .size()
        .reset_index(name="value")
        .sort_values("value", ascending=False)
        .reset_index(drop=True)
    )
    return agg


def render_sankey(sankey_df: pd.DataFrame, output_html: str = "sankey.html"):
    nodes = list(pd.unique(sankey_df[["source", "target"]].values.ravel()))
    idx = {n: i for i, n in enumerate(nodes)}

    fig = go.Figure(go.Sankey(
        node=dict(label=nodes, pad=15, thickness=20),
        link=dict(
            source=[idx[s] for s in sankey_df["source"]],
            target=[idx[t] for t in sankey_df["target"]],
            value=sankey_df["value"].tolist(),
            label=sankey_df["keyword"].tolist(),
        ),
    ))
    fig.update_layout(title="Telecom Support Keyword Flow", font_size=12)
    fig.write_html(output_html)
    return fig
