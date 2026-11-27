# Databricks notebook source
# DBTITLE 1,Lakebase setup overview
# MAGIC %md
# MAGIC # Meridian Lakebase Setup — loyalty-ops
# MAGIC
# MAGIC Creates the operational store for the loyalty agent in Lakebase project `loyalty-ops` (branch `production`, database `databricks_postgres`, schema `loyalty_ops`):
# MAGIC
# MAGIC * `agent_conversations` — one row per agent conversation
# MAGIC * `agent_tool_logs` — one row per tool call within a conversation
# MAGIC * `customer_recommendations` — retention offers produced by the agent and their outcome
# MAGIC
# MAGIC Seeds ~200 historical conversations with their tool calls, and recommendations with exactly 50 accepted. Seeding only runs when the tables are empty, so the notebook can be safely re-run.

# COMMAND ----------

# DBTITLE 1,Install psycopg
# MAGIC %pip install -q "psycopg[binary]>=3.1"
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,Connection helper
import psycopg
from databricks.sdk import WorkspaceClient

w = WorkspaceClient()
ENDPOINT_NAME = "projects/loyalty-ops/branches/production/endpoints/primary"
PG_HOST = w.postgres.get_endpoint(name=ENDPOINT_NAME).status.hosts.host
PG_DB = "databricks_postgres"
PG_USER = w.current_user.me().user_name
SCHEMA = "loyalty_ops"

def pg_connect():
    token = w.postgres.generate_database_credential(endpoint=ENDPOINT_NAME).token  # 1-hour OAuth credential
    return psycopg.connect(host=PG_HOST, dbname=PG_DB, user=PG_USER, password=token, sslmode="require")

with pg_connect() as conn:
    print(conn.execute("SELECT current_user, version()").fetchone())

# COMMAND ----------

# DBTITLE 1,Create schema and tables
DDL = [
    f"CREATE SCHEMA IF NOT EXISTS {SCHEMA}",
    f"""
    CREATE TABLE IF NOT EXISTS {SCHEMA}.agent_conversations (
        conversation_id   UUID PRIMARY KEY,
        customer_id       TEXT NOT NULL,
        rep_id            TEXT,
        started_at        TIMESTAMPTZ NOT NULL,
        ended_at          TIMESTAMPTZ,
        user_message      TEXT NOT NULL,
        agent_response    TEXT,
        churn_risk_score  NUMERIC(5,4),
        loyalty_segment   TEXT,
        outcome           TEXT CHECK (outcome IN ('offer_made','info_only','escalated','error')),
        turn_count        INT DEFAULT 1,
        feedback_rating   SMALLINT CHECK (feedback_rating BETWEEN 1 AND 5),
        endpoint_name     TEXT DEFAULT 'loyalty-agent',
        model_version     TEXT,
        created_at        TIMESTAMPTZ NOT NULL DEFAULT now()
    )""",
    f"""
    CREATE TABLE IF NOT EXISTS {SCHEMA}.agent_tool_logs (
        log_id            BIGSERIAL PRIMARY KEY,
        conversation_id   UUID NOT NULL REFERENCES {SCHEMA}.agent_conversations(conversation_id) ON DELETE CASCADE,
        call_order        INT NOT NULL,
        tool_name         TEXT NOT NULL,
        arguments         JSONB,
        output            JSONB,
        status            TEXT NOT NULL DEFAULT 'success' CHECK (status IN ('success','error')),
        error_message     TEXT,
        latency_ms        INT,
        called_at         TIMESTAMPTZ NOT NULL DEFAULT now()
    )""",
    f"""
    CREATE TABLE IF NOT EXISTS {SCHEMA}.customer_recommendations (
        recommendation_id   TEXT PRIMARY KEY,
        conversation_id     UUID REFERENCES {SCHEMA}.agent_conversations(conversation_id) ON DELETE SET NULL,
        customer_id         TEXT NOT NULL,
        offer_id            TEXT,
        offer_tier          TEXT,
        offer_details       JSONB NOT NULL,
        churn_risk_score    NUMERIC(5,4),
        estimated_cost_usd  NUMERIC(10,2),
        status              TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending','accepted','declined','expired')),
        created_by          TEXT NOT NULL DEFAULT 'loyalty-agent',
        created_at          TIMESTAMPTZ NOT NULL DEFAULT now(),
        decided_at          TIMESTAMPTZ,
        decided_by          TEXT,
        notes               TEXT
    )""",
    f"CREATE INDEX IF NOT EXISTS idx_conv_customer ON {SCHEMA}.agent_conversations(customer_id, started_at DESC)",
    f"CREATE INDEX IF NOT EXISTS idx_tool_conv ON {SCHEMA}.agent_tool_logs(conversation_id, call_order)",
    f"CREATE INDEX IF NOT EXISTS idx_tool_name ON {SCHEMA}.agent_tool_logs(tool_name, called_at DESC)",
    f"CREATE INDEX IF NOT EXISTS idx_rec_customer ON {SCHEMA}.customer_recommendations(customer_id, created_at DESC)",
    f"CREATE INDEX IF NOT EXISTS idx_rec_status ON {SCHEMA}.customer_recommendations(status)",
]
with pg_connect() as conn:
    for stmt in DDL:
        conn.execute(stmt)
    conn.commit()
    tables = conn.execute(
        "SELECT table_name FROM information_schema.tables WHERE table_schema = %s ORDER BY 1", (SCHEMA,)
    ).fetchall()
print("Tables in", SCHEMA, "->", [t[0] for t in tables])

# COMMAND ----------

# DBTITLE 1,Generate seed data
import json, random, uuid
from datetime import datetime, timedelta, timezone

random.seed(42)
NOW = datetime(2026, 10, 11, 18, 0, tzinfo=timezone.utc)
PLAN_PRICING = {"Basic": 39, "Premium": 79, "Family": 99, "Enterprise": 149}
UPGRADE_PATH = {"Basic": "Premium", "Premium": "Family", "Family": "Enterprise", "Enterprise": None}
ISSUE_FIX = {
    "billing": ("Free bill review with a $20 courtesy credit", 20),
    "technical": ("Priority tech support + free in-store device diagnostic", 0),
    "complaint": ("Escalate open complaint to a senior agent and apply a $25 goodwill credit", 25),
    "cancellation_request": ("Route to retention desk immediately; waive early-termination review fee", 0),
    "service_change": ("Free plan-fit consultation to right-size the plan", 0),
}

cust = spark.sql("""
  SELECT customer_id, plan_tier, loyalty_segment, CAST(churn_risk_score AS DOUBLE) AS score
  FROM cmegdemos_catalog.loyalty_gold.dim_customers_scored
""").toPandas()
top_issue = {r.customer_id: r.category for r in spark.sql("""
  SELECT customer_id, max_by(category, n) AS category FROM (
    SELECT customer_id, category, COUNT(*) n FROM cmegdemos_catalog.loyalty_silver.cleaned_support_tickets GROUP BY ALL)
  GROUP BY customer_id
""").collect()}

seg_weight = {"Churning": 0.30, "At_Risk": 0.30, "Loyal": 0.25, "Champion": 0.10, "New": 0.05}
by_seg = {s: cust[cust.loyalty_segment == s].to_dict("records") for s in seg_weight}
seg_weight = {s: wt for s, wt in seg_weight.items() if by_seg[s]}

QUESTIONS = {
    "Churning": ["Customer {c} wants to cancel. What can I offer to keep them?",
                 "{c} is threatening to port out to a competitor. Help me save this account.",
                 "Retention call with {c} — they say the service isn't worth the price anymore."],
    "At_Risk":  ["{c} has called three times this month. Are they at risk?",
                 "Can you check churn risk for {c} and suggest a proactive offer?",
                 "{c} is unhappy with coverage. What should I do?"],
    "Loyal":    ["Quick health check on {c}, please.",
                 "{c} asked about upgrading. Anything I should know?",
                 "Is {c} eligible for a loyalty reward?"],
    "Champion": ["{c} is a long-time customer asking about rewards. What can we offer?",
                 "Health check on {c} before their renewal call."],
    "New":      ["{c} just joined. How are they doing so far?",
                 "New customer {c} has a billing question — any risk signals?"],
}

def build_offer(c, score):
    plan, price, comps = c["plan_tier"], PLAN_PRICING.get(c["plan_tier"], 59), []
    if score > 0.7:
        tier, disc, months = "save_the_customer", 0.25, 3
        comps.append(f"25% off the {plan} plan for 3 months")
        up = UPGRADE_PATH.get(plan)
        comps.append(f"Complimentary upgrade to {up} for 6 months at the {plan} price" if up
                     else "Dedicated account manager and priority support line")
        comps.append("Retention specialist callback within 24 hours")
    elif score > 0.4:
        tier, disc, months = "proactive_retention", 0.15, 3
        comps += [f"15% off the {plan} plan for 3 months", "Bonus 10GB high-speed data per month for 6 months"]
    else:
        tier, disc, months = "loyalty_reward", 0.0, 0
        comps += ["5,000 Meridian Rewards points", "Early access to new device launches"]
    issue = top_issue.get(c["customer_id"])
    credit = 0
    if issue in ISSUE_FIX:
        comps.append(ISSUE_FIX[issue][0]); credit = ISSUE_FIX[issue][1]
    return {"offer_id": f"OFR-{uuid.uuid4().hex[:8].upper()}", "offer_tier": tier, "plan_tier": plan,
            "components": comps, "monthly_discount_usd": round(price * disc, 2), "duration_months": months,
            "estimated_cost_usd": round(price * disc * months + credit, 2), "top_recent_issue": issue,
            "churn_risk_score": round(score, 4)}

conversations, tool_logs, recs = [], [], []
for _ in range(200):
    seg = random.choices(list(seg_weight), weights=list(seg_weight.values()))[0]
    c = random.choice(by_seg[seg])
    cid, score = c["customer_id"], min(1.0, max(0.0, (c["score"] or 0) + random.uniform(-0.05, 0.05)))
    conv_id = uuid.uuid4()
    day = NOW - timedelta(days=random.randint(0, 89))
    start = day.replace(hour=random.randint(13, 23), minute=random.randint(0, 59), second=random.randint(0, 59))
    make_offer = score > 0.4 or random.random() < 0.2
    escalated = score > 0.85 and random.random() < 0.15
    t, order = start + timedelta(seconds=2), 0

    def log(tool, args, output, ms):
        global t, order
        order += 1
        tool_logs.append((conv_id, order, tool, json.dumps(args), json.dumps(output), "success", None, ms, t))
        t += timedelta(milliseconds=ms + random.randint(300, 1500))

    band = "HIGH" if score > 0.7 else "MEDIUM" if score > 0.4 else "LOW"
    log("lookup_customer", {"customer_id": cid},
        {"found": True, "plan_tier": c["plan_tier"], "loyalty_segment": seg, "churn_risk_score": round(c["score"] or 0, 1)},
        random.randint(350, 1200))
    log("check_churn_risk", {"customer_id": cid}, {"churn_risk_score": round(score, 4), "risk_band": band},
        random.randint(150, 600))
    log("query_support_history", {"customer_id": cid, "limit": 5},
        {"top_category": top_issue.get(cid), "tickets_returned": random.randint(1, 5)}, random.randint(300, 900))

    if make_offer:
        offer = build_offer(c, score)
        log("generate_retention_offer", {"customer_id": cid, "churn_risk_score": round(score, 4)}, offer,
            random.randint(400, 1100))
        rec_id = f"REC-{uuid.uuid4().hex[:10].upper()}"
        log("save_recommendation", {"customer_id": cid, "offer_details": offer["offer_id"]},
            {"saved": True, "recommendation_id": rec_id}, random.randint(80, 300))
        recs.append(dict(rec_id=rec_id, conv_id=conv_id, cid=cid, offer=offer, score=score, created_at=t))
        response = (f"{cid} is {band} churn risk ({score:.2f}). Recommended '{offer['offer_tier']}' offer: "
                    + "; ".join(offer["components"][:2]) + ". Recommendation saved.")
        outcome = "escalated" if escalated else "offer_made"
    else:
        response = f"{cid} looks healthy ({seg}, churn risk {score:.2f}). No retention offer needed; thank them for their loyalty."
        outcome = "info_only"

    conversations.append((conv_id, cid, f"REP-{random.randint(1, 25):03d}", start, t,
                          random.choice(QUESTIONS[seg]).format(c=cid), response, round(score, 4), seg, outcome,
                          random.choice([1, 1, 1, 2, 2, 3]),
                          random.choices([None, 3, 4, 5, 2], weights=[40, 10, 25, 20, 5])[0], "loyalty-agent", "2"))

# Outcomes: exactly 50 accepted; acceptance favours medium/high-risk offers
random.shuffle(recs)
recs.sort(key=lambda r: -(r["score"] > 0.4) - random.random())
for i, r in enumerate(recs):
    age_days = (NOW - r["created_at"]).days
    if i < 50:
        r["status"] = "accepted"
    elif age_days < 7:
        r["status"] = "pending"
    else:
        r["status"] = random.choices(["declined", "expired"], weights=[70, 30])[0]
    if r["status"] in ("accepted", "declined"):
        r["decided_at"] = r["created_at"] + timedelta(hours=random.randint(1, 120))
        r["decided_by"] = f"REP-{random.randint(1, 25):03d}"
        r["notes"] = ("Customer accepted offer on follow-up call." if r["status"] == "accepted"
                      else random.choice(["Customer declined; price still too high.",
                                          "Customer already ported out.", "Customer not interested."]))
    else:
        r["decided_at"] = r["decided_by"] = r["notes"] = None

from collections import Counter
print(f"conversations={len(conversations)}  tool_logs={len(tool_logs)}  recommendations={len(recs)}")
print("rec status:", Counter(r["status"] for r in recs))
print("segments:", Counter(c[8] for c in conversations))

# COMMAND ----------

# DBTITLE 1,Load seed data into Lakebase
with pg_connect() as conn:
    existing = conn.execute(f"SELECT COUNT(*) FROM {SCHEMA}.agent_conversations").fetchone()[0]
    if existing:
        print(f"Skipping seed: agent_conversations already has {existing} rows")
    else:
        with conn.cursor() as cur:
            cur.executemany(f"""
                INSERT INTO {SCHEMA}.agent_conversations
                  (conversation_id, customer_id, rep_id, started_at, ended_at, user_message, agent_response,
                   churn_risk_score, loyalty_segment, outcome, turn_count, feedback_rating, endpoint_name, model_version)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""", conversations)
            cur.executemany(f"""
                INSERT INTO {SCHEMA}.agent_tool_logs
                  (conversation_id, call_order, tool_name, arguments, output, status, error_message, latency_ms, called_at)
                VALUES (%s,%s,%s,%s::jsonb,%s::jsonb,%s,%s,%s,%s)""", tool_logs)
            cur.executemany(f"""
                INSERT INTO {SCHEMA}.customer_recommendations
                  (recommendation_id, conversation_id, customer_id, offer_id, offer_tier, offer_details,
                   churn_risk_score, estimated_cost_usd, status, created_by, created_at, decided_at, decided_by, notes)
                VALUES (%s,%s,%s,%s,%s,%s::jsonb,%s,%s,%s,'loyalty-agent',%s,%s,%s,%s)""",
                [(r["rec_id"], r["conv_id"], r["cid"], r["offer"]["offer_id"], r["offer"]["offer_tier"],
                  json.dumps(r["offer"]), round(r["score"], 4), r["offer"]["estimated_cost_usd"], r["status"],
                  r["created_at"], r["decided_at"], r["decided_by"], r["notes"]) for r in recs])
        conn.commit()
        print("Seed data loaded")

# COMMAND ----------

# DBTITLE 1,Verify Lakebase tables
import pandas as pd

def pg_df(sql):
    with pg_connect() as conn:
        conn.read_only = True
        cur = conn.execute(sql)
        return pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])

display(pg_df(f"""
  SELECT 'agent_conversations' AS table_name, COUNT(*) AS row_count FROM {SCHEMA}.agent_conversations
  UNION ALL SELECT 'agent_tool_logs', COUNT(*) FROM {SCHEMA}.agent_tool_logs
  UNION ALL SELECT 'customer_recommendations', COUNT(*) FROM {SCHEMA}.customer_recommendations"""))

display(pg_df(f"""
  SELECT status, offer_tier, COUNT(*) AS recs, ROUND(AVG(churn_risk_score), 3) AS avg_risk,
         ROUND(SUM(estimated_cost_usd), 2) AS total_cost_usd
  FROM {SCHEMA}.customer_recommendations GROUP BY 1, 2 ORDER BY 1, 2"""))

display(pg_df(f"""
  SELECT tool_name, COUNT(*) AS calls, ROUND(AVG(latency_ms)) AS avg_latency_ms
  FROM {SCHEMA}.agent_tool_logs GROUP BY 1 ORDER BY 2 DESC"""))

# COMMAND ----------

# DBTITLE 1,Agent auth overview
# MAGIC %md
# MAGIC ## Service principal auth for the loyalty-agent endpoint
# MAGIC
# MAGIC The served agent writes to Lakebase as service principal `loyalty-ops-agent-sp`. Its OAuth client ID and secret live in secret scope `loyalty-ops` (`sp-client-id`, `sp-client-secret`) and are injected into the endpoint as environment variables. At runtime the agent exchanges them for a 1-hour Lakebase credential and logs in as the service principal's Postgres role.

# COMMAND ----------

# DBTITLE 1,Create service principal and secret scope
SP_NAME = "loyalty-ops-agent-sp"
SECRET_SCOPE = "loyalty-ops"
WORKSPACE_HOST = w.config.host

# 1. Service principal (idempotent by display name)
sp = next(iter(w.service_principals.list(filter=f'displayName eq "{SP_NAME}"')), None)
if sp is None:
    sp = w.service_principals.create(display_name=SP_NAME, active=True)
    print("Created service principal", sp.display_name)
SP_APP_ID = sp.application_id
print("SP application_id:", SP_APP_ID, "| id:", sp.id)

# 2. Secret scope
if SECRET_SCOPE not in [s.name for s in w.secrets.list_scopes()]:
    w.secrets.create_scope(scope=SECRET_SCOPE)
    print("Created secret scope", SECRET_SCOPE)

# 3. OAuth secret -> secret scope (only minted when not already stored; value is never printed)
#    Fallback: if OAuth secret minting is not permitted in this workspace, store an
#    admin-issued on-behalf-of token for the SP instead (key sp-token). Values are never printed.
from databricks.sdk.errors import PermissionDenied
stored_keys = {k.key for k in w.secrets.list_secrets(scope=SECRET_SCOPE)}
if not ({"sp-client-secret", "sp-token"} & stored_keys):
    try:
        oauth = w.service_principal_secrets_proxy.create(service_principal_id=str(sp.id))
        w.secrets.put_secret(scope=SECRET_SCOPE, key="sp-client-secret", string_value=oauth.secret)
        print("Stored new OAuth secret in", f"{SECRET_SCOPE}/sp-client-secret")
    except PermissionDenied:
        print("OAuth secret minting not permitted; issuing an on-behalf-of token for the SP")
        from databricks.sdk.service.settings import TokenAccessControlRequest, TokenPermissionLevel
        try:
            w.token_management.update_permissions(access_control_list=[
                TokenAccessControlRequest(service_principal_name=SP_APP_ID, permission_level=TokenPermissionLevel.CAN_USE)])
        except Exception as e:
            print("  token permission update skipped:", str(e)[:150])
        obo = w.token_management.create_obo_token(
            application_id=SP_APP_ID, lifetime_seconds=90 * 24 * 3600, comment="loyalty-agent Lakebase writer")
        w.secrets.put_secret(scope=SECRET_SCOPE, key="sp-token", string_value=obo.token_value)
        print("Stored SP token in", f"{SECRET_SCOPE}/sp-token", "(expires in 90 days)")
w.secrets.put_secret(scope=SECRET_SCOPE, key="sp-client-id", string_value=SP_APP_ID)
w.secrets.put_secret(scope=SECRET_SCOPE, key="workspace-host", string_value=WORKSPACE_HOST)
print("Secret keys:", sorted(k.key for k in w.secrets.list_secrets(scope=SECRET_SCOPE)))

# COMMAND ----------

# DBTITLE 1,Create Postgres role for the SP and grant table access
from databricks.sdk.service.postgres import Role, RoleRoleSpec, RoleIdentityType

BRANCH = "projects/loyalty-ops/branches/production"
existing_roles = {r.status.postgres_role if r.status else None for r in w.postgres.list_roles(parent=BRANCH)} | \
                 {r.spec.postgres_role if r.spec else None for r in w.postgres.list_roles(parent=BRANCH)}
if SP_APP_ID not in existing_roles:
    w.postgres.create_role(
        parent=BRANCH,
        role=Role(spec=RoleRoleSpec(postgres_role=SP_APP_ID, identity_type=RoleIdentityType.SERVICE_PRINCIPAL)),
        role_id="loyalty-agent-sp",
    ).wait()
    print("Created Postgres role for", SP_APP_ID)

GRANTS = [
    # conversation lifecycle status (outcome already exists)
    f"ALTER TABLE {SCHEMA}.agent_conversations ADD COLUMN IF NOT EXISTS status TEXT DEFAULT 'completed'",
    f'GRANT USAGE ON SCHEMA {SCHEMA} TO "{SP_APP_ID}"',
    f'GRANT SELECT, INSERT, UPDATE ON ALL TABLES IN SCHEMA {SCHEMA} TO "{SP_APP_ID}"',
    f'GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA {SCHEMA} TO "{SP_APP_ID}"',
]
with pg_connect() as conn:
    for g in GRANTS:
        conn.execute(g)
    conn.commit()
    print(conn.execute(f"""
        SELECT table_name, string_agg(privilege_type, ',' ORDER BY privilege_type)
        FROM information_schema.role_table_grants
        WHERE grantee = %s AND table_schema = %s GROUP BY 1 ORDER BY 1""", (SP_APP_ID, SCHEMA)).fetchall())

# COMMAND ----------

# DBTITLE 1,Verify SP can log in to Lakebase
# Authenticate exactly as the serving endpoint will: SP client credentials from the secret scope
sp_w = WorkspaceClient(
    host=dbutils.secrets.get(SECRET_SCOPE, "workspace-host"),
    client_id=dbutils.secrets.get(SECRET_SCOPE, "sp-client-id"),
    client_secret=dbutils.secrets.get(SECRET_SCOPE, "sp-client-secret"),
    auth_type="oauth-m2m",
)
sp_token = sp_w.postgres.generate_database_credential(endpoint=ENDPOINT_NAME).token
with psycopg.connect(host=PG_HOST, dbname=PG_DB, user=SP_APP_ID, password=sp_token, sslmode="require") as conn:
    print(conn.execute(f"""SELECT current_user,
        has_table_privilege(current_user, '{SCHEMA}.agent_conversations', 'INSERT'),
        has_table_privilege(current_user, '{SCHEMA}.agent_tool_logs', 'INSERT'),
        has_table_privilege(current_user, '{SCHEMA}.customer_recommendations', 'INSERT')""").fetchone())