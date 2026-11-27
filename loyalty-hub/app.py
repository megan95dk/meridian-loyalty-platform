"""loyalty-hub — Meridian Wireless Customer Loyalty Intelligence (Databricks App, Streamlit).

Tabs
  1. Customer Health Dashboard  -> SQL warehouse over loyalty_gold.dim_customers_scored + fct_customer_health
  2. AI Agent Chat              -> loyalty-agent serving endpoint; every interaction persisted to Lakebase
  3. Genie Analytics            -> Meridian Loyalty Analytics Genie space (Conversation API)

Auth: the app service principal (injected by Databricks Apps) via WorkspaceClient().
"""

import json
import os
import time

import altair as alt
import pandas as pd
import psycopg
import streamlit as st
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.sql import StatementState

# ── Configuration (env vars come from app.yaml resources; defaults match the demo workspace) ──
WAREHOUSE_ID = os.getenv("DATABRICKS_WAREHOUSE_ID", "57b12637b3036c51")
AGENT_ENDPOINT = os.getenv("AGENT_ENDPOINT", "loyalty-agent")
GENIE_SPACE_ID = os.getenv("GENIE_SPACE_ID", "01f1c5c8b3841569ad2efb7f9260cfe6")
LAKEBASE_ENDPOINT = os.getenv("LAKEBASE_ENDPOINT", "projects/loyalty-ops/branches/production/endpoints/primary")
LAKEBASE_DB = os.getenv("LAKEBASE_DB", "databricks_postgres")
LB_SCHEMA = "loyalty_ops"

CUSTOMERS = "cmegdemos_catalog.loyalty_gold.dim_customers_scored"  # ML-scored table, not the dim_customers MV
HEALTH = "cmegdemos_catalog.loyalty_gold.fct_customer_health"

SEGMENT_ORDER = ["Champion", "Loyal", "Churning", "New"]
SEGMENT_COLORS = ["#2E7D32", "#1565C0", "#C62828", "#F9A825"]
BAND_ORDER = ["HIGH", "MEDIUM", "LOW"]
BAND_COLORS = ["#C62828", "#EF6C00", "#2E7D32"]

st.set_page_config(page_title="Meridian Loyalty Hub", page_icon="📡", layout="wide")


@st.cache_resource
def ws() -> WorkspaceClient:
    return WorkspaceClient()


# ── SQL warehouse helper ──
@st.cache_data(ttl=600, show_spinner=False)
def run_sql(statement: str) -> pd.DataFrame:
    w = ws()
    resp = w.statement_execution.execute_statement(
        warehouse_id=WAREHOUSE_ID, statement=statement, wait_timeout="50s"
    )
    while resp.status.state in (StatementState.PENDING, StatementState.RUNNING):
        time.sleep(1)
        resp = w.statement_execution.get_statement(resp.statement_id)
    if resp.status.state != StatementState.SUCCEEDED:
        msg = resp.status.error.message if resp.status.error else str(resp.status.state)
        raise RuntimeError(f"Query failed: {msg}")
    cols = [c.name for c in resp.manifest.schema.columns]
    rows = (resp.result.data_array if resp.result else None) or []
    df = pd.DataFrame(rows, columns=cols)
    for c in df.columns:  # Statement Execution returns strings; coerce numerics
        conv = pd.to_numeric(df[c], errors="coerce")
        if conv.notna().sum() == df[c].notna().sum() and df[c].notna().any():
            df[c] = conv
    return df


# ── Lakebase writer (same contract as lakebase_writer.py) ──
def lakebase_connect() -> psycopg.Connection:
    w = ws()
    host = w.postgres.get_endpoint(name=LAKEBASE_ENDPOINT).status.hosts.host
    token = w.postgres.generate_database_credential(endpoint=LAKEBASE_ENDPOINT).token
    user = os.getenv("DATABRICKS_CLIENT_ID") or w.current_user.me().user_name
    return psycopg.connect(host=host, port=5432, dbname=LAKEBASE_DB, user=user,
                           password=token, sslmode="require")


def _j(v):
    return json.dumps(v, default=str) if v is not None else None


def persist_interaction(record: dict, rep_id: str | None = None) -> dict:
    c = record["conversation"]
    cid = c.get("customer_id") or "UNKNOWN"
    with lakebase_connect() as conn, conn.transaction():
        conn.execute(f"""
            INSERT INTO {LB_SCHEMA}.agent_conversations
              (conversation_id, customer_id, rep_id, started_at, user_message, status, turn_count, endpoint_name)
            VALUES (%s, %s, %s, %s, %s, 'in_progress', %s, %s)
            ON CONFLICT (conversation_id) DO NOTHING""",
            (c["conversation_id"], cid, rep_id or c.get("rep_id"), c["started_at"],
             c.get("user_message") or "", c.get("turn_count") or 1, AGENT_ENDPOINT))
        n_tools = 0
        for t in record.get("tool_logs", []):
            n_tools += conn.execute(f"""
                INSERT INTO {LB_SCHEMA}.agent_tool_logs
                  (conversation_id, call_order, tool_name, arguments, output, status, error_message, latency_ms, called_at)
                VALUES (%s, %s, %s, %s::jsonb, %s::jsonb, %s, %s, %s, %s)
                ON CONFLICT (conversation_id, call_order) DO NOTHING""",
                (c["conversation_id"], t["call_order"], t["tool_name"], _j(t.get("arguments")),
                 _j(t.get("output")), t.get("status", "success"), t.get("error_message"),
                 t.get("latency_ms"), t["called_at"])).rowcount
        n_recs = 0
        for r in record.get("recommendations", []):
            n_recs += conn.execute(f"""
                INSERT INTO {LB_SCHEMA}.customer_recommendations
                  (recommendation_id, conversation_id, customer_id, offer_id, offer_tier, offer_details,
                   churn_risk_score, estimated_cost_usd, status, created_by, created_at)
                VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s, %s, 'pending', 'loyalty-hub', %s)
                ON CONFLICT (recommendation_id) DO NOTHING""",
                (r["recommendation_id"], c["conversation_id"], r.get("customer_id") or cid, r.get("offer_id"),
                 r.get("offer_tier"), _j(r.get("offer_details") or {}), r.get("churn_risk_score"),
                 r.get("estimated_cost_usd"), r["created_at"])).rowcount
        conn.execute(f"""
            UPDATE {LB_SCHEMA}.agent_conversations
               SET ended_at = %s, status = %s, outcome = %s, agent_response = %s,
                   churn_risk_score = %s, loyalty_segment = %s, customer_id = %s
             WHERE conversation_id = %s""",
            (c.get("ended_at"), c.get("status") or "completed", c.get("outcome"), c.get("agent_response"),
             c.get("churn_risk_score"), c.get("loyalty_segment"), cid, c["conversation_id"]))
    return {"conversation_id": c["conversation_id"], "tool_logs": n_tools, "recommendations": n_recs}


# ── Header ──
st.title("📡 Meridian Loyalty Hub")
st.caption("Customer health, churn risk, and retention intelligence for Meridian Wireless support teams.")

tab_dash, tab_agent, tab_genie = st.tabs(["📊 Customer Health Dashboard", "🤖 AI Agent Chat", "🔎 Genie Analytics"])

# ════════════════════════════════════════════════════════════════════════════════════════════
# Tab 1 — Customer Health Dashboard
# ══════════════════════════════════════════════════════════════════════════════════════════
with tab_dash:
    try:
        kpi = run_sql(f"""
            SELECT COUNT(*) AS customers,
                   SUM(CASE WHEN loyalty_segment = 'Churning' THEN 1 ELSE 0 END) AS churning,
                   ROUND(AVG(CAST(churn_risk_score AS DOUBLE)), 3) AS avg_risk,
                   ROUND(SUM(lifetime_value), 0) AS total_ltv
            FROM {CUSTOMERS}""")
        nps = run_sql(f"""
            SELECT ROUND(AVG(nps_score), 1) AS avg_nps_30d
            FROM {HEALTH}
            WHERE date >= date_sub((SELECT MAX(date) FROM {HEALTH}), 30)""")
        k = kpi.iloc[0]
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Total customers", f"{int(k.customers):,}")
        c2.metric("Churning", f"{int(k.churning):,}", f"{k.churning / k.customers:.1%} of base", delta_color="inverse")
        c3.metric("Avg churn risk", f"{k.avg_risk:.3f}")
        c4.metric("Avg NPS (last 30d)", f"{nps.iloc[0].avg_nps_30d:.1f}")
        c5.metric("Total lifetime value", f"${k.total_ltv:,.0f}")

        st.divider()
        left, right = st.columns(2)

        with left:
            st.subheader("Loyalty segment distribution")
            seg = run_sql(f"""
                SELECT loyalty_segment, COUNT(*) AS customers
                FROM {CUSTOMERS} GROUP BY loyalty_segment""")
            st.altair_chart(
                alt.Chart(seg).mark_bar().encode(
                    x=alt.X("loyalty_segment:N", sort=SEGMENT_ORDER, title=None),
                    y=alt.Y("customers:Q", title="Customers"),
                    color=alt.Color("loyalty_segment:N", scale=alt.Scale(domain=SEGMENT_ORDER, range=SEGMENT_COLORS), legend=None),
                    tooltip=["loyalty_segment", "customers"],
                ).properties(height=320),
                use_container_width=True,
            )

        with right:
            st.subheader("Churn risk band by plan tier")
            band = run_sql(f"""
                SELECT plan_tier,
                       CASE WHEN churn_risk_score > 0.7 THEN 'HIGH'
                            WHEN churn_risk_score >= 0.4 THEN 'MEDIUM' ELSE 'LOW' END AS risk_band,
                       COUNT(*) AS customers
                FROM {CUSTOMERS} GROUP BY ALL""")
            st.altair_chart(
                alt.Chart(band).mark_bar().encode(
                    x=alt.X("plan_tier:N", sort=["Basic", "Premium", "Family", "Enterprise"], title=None),
                    xOffset=alt.XOffset("risk_band:N", sort=BAND_ORDER),
                    y=alt.Y("customers:Q", title="Customers"),
                    color=alt.Color("risk_band:N", scale=alt.Scale(domain=BAND_ORDER, range=BAND_COLORS), title="Risk band"),
                    tooltip=["plan_tier", "risk_band", "customers"],
                ).properties(height=320),
                use_container_width=True,
            )

        left, right = st.columns(2)
        with left:
            st.subheader("Weekly NPS trend by segment (last 90 days)")
            trend = run_sql(f"""
                SELECT CAST(date_trunc('week', h.date) AS DATE) AS week, c.loyalty_segment,
                       ROUND(AVG(h.nps_score), 1) AS avg_nps
                FROM {HEALTH} h JOIN {CUSTOMERS} c ON h.customer_id = c.customer_id
                WHERE h.date >= date_sub((SELECT MAX(date) FROM {HEALTH}), 90)
                GROUP BY ALL ORDER BY week""")
            trend["week"] = pd.to_datetime(trend["week"])
            st.altair_chart(
                alt.Chart(trend).mark_line(point=True).encode(
                    x=alt.X("week:T", title=None),
                    y=alt.Y("avg_nps:Q", title="Avg NPS"),
                    color=alt.Color("loyalty_segment:N", scale=alt.Scale(domain=SEGMENT_ORDER, range=SEGMENT_COLORS), title="Segment"),
                    tooltip=["week:T", "loyalty_segment", "avg_nps"],
                ).properties(height=320),
                use_container_width=True,
            )

        with right:
            st.subheader("Monthly spend by region")
            spend = run_sql(f"""
                WITH cm AS (
                  SELECT h.customer_id, CAST(date_trunc('month', h.date) AS DATE) AS month,
                         AVG(h.monthly_spend) AS spend
                  FROM {HEALTH} h GROUP BY ALL)
                SELECT cm.month, c.region, ROUND(SUM(cm.spend), 2) AS total_spend
                FROM cm JOIN {CUSTOMERS} c ON cm.customer_id = c.customer_id
                GROUP BY ALL ORDER BY cm.month""")
            spend["month"] = pd.to_datetime(spend["month"])
            st.altair_chart(
                alt.Chart(spend).mark_area().encode(
                    x=alt.X("month:T", title=None),
                    y=alt.Y("total_spend:Q", stack="zero", title="Monthly spend (USD)"),
                    color=alt.Color("region:N", title="Region"),
                    tooltip=["month:T", "region", alt.Tooltip("total_spend:Q", format="$,.0f")],
                ).properties(height=320),
                use_container_width=True,
            )

        st.subheader("Highest-risk customers")
        top = run_sql(f"""
            SELECT customer_id, plan_tier, region, loyalty_segment,
                   CAST(churn_risk_score AS DOUBLE) AS churn_risk_score,
                   ROUND(lifetime_value, 2) AS lifetime_value, last_interaction_date
            FROM {CUSTOMERS}
            WHERE churn_risk_score > 0.7
            ORDER BY churn_risk_score DESC, lifetime_value DESC LIMIT 25""")
        st.dataframe(
            top, use_container_width=True, hide_index=True,
            column_config={
                "churn_risk_score": st.column_config.ProgressColumn("Churn risk", min_value=0, max_value=1, format="%.2f"),
                "lifetime_value": st.column_config.NumberColumn("Lifetime value", format="$%.2f"),
            },
        )
        st.caption("Risk bands: HIGH > 0.7 · MEDIUM 0.4–0.7 · LOW < 0.4. Scores from churn-risk-scorer batch scoring.")
    except Exception as e:
        st.error(f"Could not load dashboard data: {e}")

# ══════════════════════════════════════════════════════════════════════════════════════════
# Tab 2 — AI Agent Chat
# ══════════════════════════════════════════════════════════════════════════════════════════
TOOL_ICONS = {
    "lookup_customer": "👤", "check_churn_risk": "📉", "query_support_history": "🎫",
    "generate_retention_offer": "🎁", "save_recommendation": "💾",
}


def render_tool_calls(tool_logs: list[dict]):
    if not tool_logs:
        return
    with st.expander(f"🔧 {len(tool_logs)} tool calls", expanded=False):
        for t in tool_logs:
            icon = TOOL_ICONS.get(t["tool_name"], "⚙️")
            status = "✅" if t.get("status") == "success" else "❌"
            st.markdown(f"{status} {icon} **{t['tool_name']}** · `{t.get('latency_ms', '?')} ms` · "
                        f"args `{json.dumps(t.get('arguments', {}))[:120]}`")


def call_agent(history: list[dict]) -> dict:
    return ws().api_client.do(
        "POST", f"/serving-endpoints/{AGENT_ENDPOINT}/invocations",
        body={"input": history, "custom_inputs": {"rep_id": st.session_state.get("rep_id") or None}},
    )


with tab_agent:
    st.subheader("Loyalty specialist agent")
    st.caption("Ask about any customer (e.g. C-0120). The agent looks up the profile, checks churn risk, reviews "
               "support history, and recommends a retention offer. Every interaction is logged to Lakebase `loyalty-ops`.")
    col_a, col_b = st.columns([3, 1])
    with col_b:
        st.text_input("Rep ID", key="rep_id", placeholder="REP-001")
        if st.button("New conversation", use_container_width=True):
            st.session_state.chat = []
            st.rerun()

    if "chat" not in st.session_state:
        st.session_state.chat = []

    with col_a:
        for m in st.session_state.chat:
            with st.chat_message(m["role"]):
                st.markdown(m["content"])
                if m["role"] == "assistant":
                    render_tool_calls(m.get("tool_logs", []))
                    if m.get("persist_note"):
                        st.caption(m["persist_note"])

    prompt = st.chat_input("e.g. Tell me about customer C-0200 and recommend a retention strategy")
    if prompt:
        st.session_state.chat.append({"role": "user", "content": prompt})
        history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.chat]
        with col_a:
            with st.chat_message("user"):
                st.markdown(prompt)
            with st.chat_message("assistant"):
                with st.spinner("Agent is working (lookup → churn risk → support history → offer)..."):
                    try:
                        resp = call_agent(history)
                        texts = [i for i in resp.get("output", []) if i.get("type") == "message"]
                        answer = texts[-1]["content"][0]["text"] if texts else "_No response text returned._"
                        record = (resp.get("custom_outputs") or {}).get("lakebase_record")
                    except Exception as e:
                        answer, record = f"⚠️ Agent call failed: {e}", None
                st.markdown(answer)
                tool_logs = record.get("tool_logs", []) if record else []
                render_tool_calls(tool_logs)
                persist_note = None
                if record:
                    try:
                        res = persist_interaction(record, rep_id=st.session_state.get("rep_id") or None)
                        persist_note = (f"💾 Saved to Lakebase · conversation `{res['conversation_id'][:8]}` · "
                                        f"{res['tool_logs']} tool logs · {res['recommendations']} recommendation(s)")
                    except Exception as e:
                        persist_note = f"⚠️ Lakebase write failed: {str(e)[:200]}"
                    st.caption(persist_note)
        st.session_state.chat.append({"role": "assistant", "content": answer,
                                      "tool_logs": tool_logs, "persist_note": persist_note})

# ══════════════════════════════════════════════════════════════════════════════════════════
# Tab 3 — Genie Analytics
# ══════════════════════════════════════════════════════════════════════════════════════════
def genie_ask(question: str, conversation_id: str | None):
    w = ws()
    if conversation_id:
        msg = w.genie.create_message_and_wait(space_id=GENIE_SPACE_ID, conversation_id=conversation_id, content=question)
    else:
        msg = w.genie.start_conversation_and_wait(space_id=GENIE_SPACE_ID, content=question)
    message_id = getattr(msg, "message_id", None) or getattr(msg, "id", None)
    out = {"conversation_id": msg.conversation_id, "text": None, "sql": None, "description": None, "df": None}
    for att in msg.attachments or []:
        if att.text and att.text.content:
            out["text"] = att.text.content
        if att.query:
            out["sql"], out["description"] = att.query.query, att.query.description
            try:
                qr = w.genie.get_message_attachment_query_result(
                    space_id=GENIE_SPACE_ID, conversation_id=msg.conversation_id,
                    message_id=message_id, attachment_id=att.attachment_id)
                sr = qr.statement_response
                cols = [c.name for c in sr.manifest.schema.columns]
                out["df"] = pd.DataFrame((sr.result.data_array if sr.result else None) or [], columns=cols)
            except Exception as e:
                out["text"] = (out["text"] or "") + f"\n\n_(Could not fetch result rows: {e})_"
    return out


with tab_genie:
    st.subheader("Meridian Loyalty Analytics (Genie)")
    st.caption("Ask ad-hoc questions in plain English. Answers come from the curated Genie space over "
               "dim_customers_scored and fct_customer_health.")
    if "genie" not in st.session_state:
        st.session_state.genie = {"conversation_id": None, "turns": []}

    suggestions = ["How many customers are in each loyalty segment?",
                   "What is the average NPS by plan tier over the last 30 days?",
                   "What is the average churn risk score by region?",
                   "How many Churning customers are on the Premium plan?"]
    cols = st.columns(len(suggestions))
    clicked = None
    for col, s in zip(cols, suggestions):
        if col.button(s, use_container_width=True):
            clicked = s
    if st.button("↺ New Genie conversation"):
        st.session_state.genie = {"conversation_id": None, "turns": []}
        st.rerun()

    for turn in st.session_state.genie["turns"]:
        with st.chat_message("user"):
            st.markdown(turn["q"])
        with st.chat_message("assistant"):
            if turn.get("text"):
                st.markdown(turn["text"])
            if turn.get("df") is not None and not turn["df"].empty:
                st.dataframe(turn["df"], use_container_width=True, hide_index=True)
            if turn.get("sql"):
                with st.expander("Generated SQL"):
                    if turn.get("description"):
                        st.caption(turn["description"])
                    st.code(turn["sql"], language="sql")

    question = st.chat_input("Ask Genie about loyalty, churn, NPS, usage or spend...", key="genie_input") or clicked
    if question:
        with st.spinner("Genie is thinking..."):
            try:
                res = genie_ask(question, st.session_state.genie["conversation_id"])
                st.session_state.genie["conversation_id"] = res["conversation_id"]
                st.session_state.genie["turns"].append({"q": question, **res})
            except Exception as e:
                st.session_state.genie["turns"].append({"q": question, "text": f"⚠️ Genie request failed: {e}"})
        st.rerun()
