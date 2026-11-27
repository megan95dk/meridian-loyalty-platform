"""Persist loyalty-agent interactions into Lakebase (project loyalty-ops, schema loyalty_ops).

The agent returns custom_outputs["lakebase_record"] = {conversation, tool_logs, recommendations}.
persist_interaction() writes it following the conversation lifecycle:
  1. INSERT agent_conversations          (status 'in_progress')
  2. INSERT agent_tool_logs              (one row per tool call)
  3. INSERT customer_recommendations     (status 'pending')
  4. UPDATE agent_conversations          (ended_at, status, outcome, response, risk, segment)
All statements are idempotent (ON CONFLICT DO NOTHING), so re-syncing the same record is safe.
Auth: the caller's Databricks identity -> short-lived Lakebase OAuth credential.
"""

import json

import psycopg
from databricks.sdk import WorkspaceClient

ENDPOINT_NAME = "projects/loyalty-ops/branches/production/endpoints/primary"
PG_DB = "databricks_postgres"
SCHEMA = "loyalty_ops"

ENSURE_DDL = [
    f"ALTER TABLE {SCHEMA}.agent_conversations ADD COLUMN IF NOT EXISTS status TEXT DEFAULT 'completed'",
    f"CREATE UNIQUE INDEX IF NOT EXISTS uq_tool_conv_order ON {SCHEMA}.agent_tool_logs(conversation_id, call_order)",
]


def connect(w: WorkspaceClient | None = None) -> psycopg.Connection:
    w = w or WorkspaceClient()
    host = w.postgres.get_endpoint(name=ENDPOINT_NAME).status.hosts.host
    token = w.postgres.generate_database_credential(endpoint=ENDPOINT_NAME).token
    return psycopg.connect(host=host, port=5432, dbname=PG_DB, user=w.current_user.me().user_name,
                           password=token, sslmode="require")


def ensure_schema(conn: psycopg.Connection) -> None:
    for stmt in ENSURE_DDL:
        conn.execute(stmt)
    conn.commit()


def _j(v):
    return json.dumps(v, default=str) if v is not None else None


def persist_interaction(conn: psycopg.Connection, record: dict, model_version: str | None = None) -> dict:
    c = record["conversation"]
    cid = c.get("customer_id") or "UNKNOWN"
    with conn.transaction():
        conv_ins = conn.execute(f"""
            INSERT INTO {SCHEMA}.agent_conversations
              (conversation_id, customer_id, rep_id, started_at, user_message, status,
               turn_count, endpoint_name, model_version)
            VALUES (%s, %s, %s, %s, %s, 'in_progress', %s, %s, %s)
            ON CONFLICT (conversation_id) DO NOTHING""",
            (c["conversation_id"], cid, c.get("rep_id"), c["started_at"], c.get("user_message") or "",
             c.get("turn_count") or 1, c.get("endpoint_name") or "loyalty-agent", model_version)).rowcount

        tool_ins = 0
        for t in record.get("tool_logs", []):
            tool_ins += conn.execute(f"""
                INSERT INTO {SCHEMA}.agent_tool_logs
                  (conversation_id, call_order, tool_name, arguments, output, status, error_message,
                   latency_ms, called_at)
                VALUES (%s, %s, %s, %s::jsonb, %s::jsonb, %s, %s, %s, %s)
                ON CONFLICT (conversation_id, call_order) DO NOTHING""",
                (c["conversation_id"], t["call_order"], t["tool_name"], _j(t.get("arguments")),
                 _j(t.get("output")), t.get("status", "success"), t.get("error_message"),
                 t.get("latency_ms"), t["called_at"])).rowcount

        rec_ins = 0
        for r in record.get("recommendations", []):
            rec_ins += conn.execute(f"""
                INSERT INTO {SCHEMA}.customer_recommendations
                  (recommendation_id, conversation_id, customer_id, offer_id, offer_tier, offer_details,
                   churn_risk_score, estimated_cost_usd, status, created_by, created_at)
                VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s, %s, 'pending', 'loyalty-agent', %s)
                ON CONFLICT (recommendation_id) DO NOTHING""",
                (r["recommendation_id"], c["conversation_id"], r.get("customer_id") or cid, r.get("offer_id"),
                 r.get("offer_tier"), _j(r.get("offer_details") or {}), r.get("churn_risk_score"),
                 r.get("estimated_cost_usd"), r["created_at"])).rowcount

        conn.execute(f"""
            UPDATE {SCHEMA}.agent_conversations
               SET ended_at = %s, status = %s, outcome = %s, agent_response = %s,
                   churn_risk_score = %s, loyalty_segment = %s, customer_id = %s
             WHERE conversation_id = %s""",
            (c.get("ended_at"), c.get("status") or "completed", c.get("outcome"), c.get("agent_response"),
             c.get("churn_risk_score"), c.get("loyalty_segment"), cid, c["conversation_id"]))
    return {"conversation_id": c["conversation_id"], "conversation_inserted": conv_ins,
            "tool_logs_inserted": tool_ins, "recommendations_inserted": rec_ins}
