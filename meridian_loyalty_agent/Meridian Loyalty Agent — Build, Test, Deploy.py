# Databricks notebook source
# DBTITLE 1,Meridian Loyalty Agent
# MAGIC %md
# MAGIC # Meridian Loyalty Agent — Build, Test, Deploy
# MAGIC
# MAGIC Tool-calling ResponsesAgent (defined in `agent.py`) that looks up customers from `dim_customers_scored`, scores churn via the `churn-risk-scorer` endpoint, reviews support history, generates a retention offer, and saves the recommendation. Logged to MLflow, registered in Unity Catalog, and deployed to the `loyalty-agent` endpoint.

# COMMAND ----------

# DBTITLE 1,Install dependencies
# MAGIC %pip install -q openai databricks-agents "psycopg[binary]>=3.1"
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# DBTITLE 1,Create recommendations staging table
# Staging store for save_recommendation until Lakebase (loyalty-ops) is wired in Step 5
spark.sql("""
CREATE TABLE IF NOT EXISTS cmegdemos_catalog.loyalty_gold.customer_recommendations (
  recommendation_id STRING COMMENT 'Unique recommendation ID (REC-XXXXXXXXXX)',
  customer_id STRING COMMENT 'Customer ID (C-XXXX)',
  offer_details STRING COMMENT 'Recommended retention offer (JSON or text) produced by loyalty-agent',
  status STRING COMMENT 'pending | accepted | declined',
  created_by STRING COMMENT 'Producer of the recommendation',
  created_at TIMESTAMP COMMENT 'Creation timestamp'
) COMMENT 'Retention recommendations saved by the Meridian loyalty agent (staging until Lakebase)'
""")
print("customer_recommendations ready")

# COMMAND ----------

# DBTITLE 1,Unit-test each tool
import json
from agent import (lookup_customer, check_churn_risk, query_support_history,
                   generate_retention_offer, SCORED_CUSTOMERS_TABLE)

cid = "C-0120"  # a Churning-segment customer
print("lookup_customer reads from:", SCORED_CUSTOMERS_TABLE)

profile = lookup_customer(cid)
print("\n[lookup_customer]\n", json.dumps(profile, indent=2, default=str))

risk = check_churn_risk(cid)
print("\n[check_churn_risk]\n", json.dumps(risk, indent=2, default=str))

hist = query_support_history(cid, limit=3)
print("\n[query_support_history]\n", json.dumps(hist, indent=2, default=str)[:1500])

offer = generate_retention_offer(cid, risk["churn_risk_score"])
print("\n[generate_retention_offer]\n", json.dumps(offer, indent=2, default=str))

# COMMAND ----------

# DBTITLE 1,End-to-end agent test
from agent import AGENT
from mlflow.types.responses import ResponsesAgentRequest

def ask(question):
    resp = AGENT.predict(ResponsesAgentRequest(input=[{"role": "user", "content": question}]))
    for item in resp.output:
        d = item.model_dump() if hasattr(item, "model_dump") else dict(item)
        if d.get("type") == "function_call":
            print(f"  -> tool: {d['name']}({d['arguments']})")
    final = [o for o in resp.output if (o.model_dump() if hasattr(o, 'model_dump') else o).get("type") == "message"]
    text = final[-1].model_dump()["content"][0]["text"] if final else ""
    print("\n" + text)

ask("Customer C-0120 called in about cancelling. What's going on and what should I offer them? Save the recommendation.")

# COMMAND ----------

# DBTITLE 1,Log agent to MLflow and register in Unity Catalog
import mlflow, openai, databricks.sdk
from mlflow import MlflowClient
from mlflow.models.resources import (
    DatabricksServingEndpoint, DatabricksSQLWarehouse, DatabricksTable,
)
from agent import (LLM_ENDPOINT, CHURN_ENDPOINT, WAREHOUSE_ID, SCORED_CUSTOMERS_TABLE,
                   HEALTH_TABLE, TICKETS_TABLE, RECOMMENDATIONS_TABLE)

mlflow.set_registry_uri("databricks-uc")
mlflow.set_experiment("/Users/megan.reiling@databricks.com/Meridian Loyalty Agent")
UC_MODEL = "cmegdemos_catalog.loyalty_gold.loyalty_agent"

resources = [
    DatabricksServingEndpoint(endpoint_name=LLM_ENDPOINT),
    DatabricksServingEndpoint(endpoint_name=CHURN_ENDPOINT),
    DatabricksSQLWarehouse(warehouse_id=WAREHOUSE_ID),
    DatabricksTable(table_name=SCORED_CUSTOMERS_TABLE),
    DatabricksTable(table_name=HEALTH_TABLE),
    DatabricksTable(table_name=TICKETS_TABLE),
    DatabricksTable(table_name=RECOMMENDATIONS_TABLE),
]
input_example = {"input": [{"role": "user", "content": "How healthy is customer C-0042 and should we offer them anything?"}]}

# Pin openai and its runtime deps explicitly (serving env did not resolve httpx transitively)
from importlib.metadata import version as _v
openai_deps = ["httpx", "httpcore", "h11", "anyio", "sniffio", "distro", "jiter", "tqdm", "pydantic", "certifi", "idna"]
pip_reqs = [
    f"mlflow=={mlflow.__version__}",
    f"databricks-sdk=={databricks.sdk.version.__version__}",
    f"openai=={openai.__version__}",
] + [f"{p}=={_v(p)}" for p in openai_deps]
print(pip_reqs)

with mlflow.start_run(run_name="loyalty_agent_v1"):
    agent_info = mlflow.pyfunc.log_model(
        name="loyalty_agent",
        python_model="agent.py",
        input_example=input_example,
        resources=resources,
        pip_requirements=pip_reqs,
    )

# Validate the logged artifact before registering
loaded = mlflow.pyfunc.load_model(agent_info.model_uri)
assert loaded.metadata.signature is not None
_ = loaded.predict(input_example)
print("Logged artifact loads and predicts OK")

reg = mlflow.register_model(agent_info.model_uri, UC_MODEL, await_registration_for=300)
agent_version = reg.version
MlflowClient(registry_uri="databricks-uc").set_registered_model_alias(UC_MODEL, "champion", agent_version)
print(f"Registered {UC_MODEL} v{agent_version} (alias: champion)")

# COMMAND ----------

# DBTITLE 1,Deploy to loyalty-agent endpoint
from databricks import agents

deployment = agents.deploy(
    UC_MODEL,
    agent_version,
    endpoint_name="loyalty-agent",
    scale_to_zero=True,
    tags={"project": "meridian-loyalty"},
)
print("Endpoint:", deployment.endpoint_name)
print("Review App:", deployment.review_app_url)

# COMMAND ----------

# DBTITLE 1,Wait for readiness and query the endpoint
import time
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import EndpointStateConfigUpdate, EndpointStateReady

w = WorkspaceClient()
ENDPOINT = "loyalty-agent"
deadline = time.time() + 1500
while time.time() < deadline:
    st = w.serving_endpoints.get(ENDPOINT).state
    if st.ready == EndpointStateReady.READY and st.config_update == EndpointStateConfigUpdate.NOT_UPDATING:
        print("loyalty-agent is READY"); break
    if st.config_update in (EndpointStateConfigUpdate.UPDATE_FAILED, EndpointStateConfigUpdate.UPDATE_CANCELED):
        raise RuntimeError(f"Deployment failed: {st.config_update}")
    print(f"waiting... ready={st.ready.value if st.ready else None} update={st.config_update.value if st.config_update else None}")
    time.sleep(30)
else:
    raise TimeoutError("loyalty-agent not ready in 25 min")

client = w.serving_endpoints.get_open_ai_client()
r = client.responses.create(model=ENDPOINT, input=[{"role": "user", "content": "Give me a quick health check on customer C-0275."}])
print(r.output[-1].content[0].text)

# COMMAND ----------

# DBTITLE 1,Call endpoint and persist interaction to Lakebase
import importlib, json
import lakebase_writer as lw
importlib.reload(lw)

QUESTION = "Tell me about customer C-0200 and recommend a retention strategy"
resp = w.api_client.do("POST", "/serving-endpoints/loyalty-agent/invocations",
                       body={"input": [{"role": "user", "content": QUESTION}]})

for item in resp["output"]:
    if item.get("type") == "function_call":
        print(f"  -> tool: {item['name']}({item['arguments'][:120]})")
print("\n" + resp["output"][-1]["content"][0]["text"])

record = resp["custom_outputs"]["lakebase_record"]
served_version = str(agent_version) if "agent_version" in globals() else None
with lw.connect(w) as conn:
    lw.ensure_schema(conn)
    result = lw.persist_interaction(conn, record, model_version=served_version)
print("\nLakebase write:", result)

# COMMAND ----------

# DBTITLE 1,Verify interaction landed in Lakebase
import pandas as pd

def pg_df(sql, params=None):
    with lw.connect(w) as conn:
        conn.read_only = True
        cur = conn.execute(sql, params)
        return pd.DataFrame(cur.fetchall(), columns=[d.name for d in cur.description])

conv_id = record["conversation"]["conversation_id"]
display(pg_df("""SELECT conversation_id, customer_id, started_at, ended_at, status, outcome,
                        churn_risk_score, loyalty_segment, model_version, left(agent_response, 120) AS response_preview
                 FROM loyalty_ops.agent_conversations ORDER BY started_at DESC LIMIT 1"""))
display(pg_df("""SELECT call_order, tool_name, arguments, status, latency_ms, called_at
                 FROM loyalty_ops.agent_tool_logs WHERE conversation_id = %s
                 ORDER BY called_at DESC LIMIT 5""", (conv_id,)))
display(pg_df("""SELECT recommendation_id, conversation_id, customer_id, offer_id, offer_tier,
                        churn_risk_score, estimated_cost_usd, status, created_at
                 FROM loyalty_ops.customer_recommendations ORDER BY created_at DESC LIMIT 1"""))