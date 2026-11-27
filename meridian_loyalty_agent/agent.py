"""Meridian Wireless Loyalty Agent.

A tool-calling ResponsesAgent that helps support reps assess customer health,
churn risk, and recommend personalized retention offers.

Tools:
  1. lookup_customer         -> reads cmegdemos_catalog.loyalty_gold.dim_customers_scored
                                (ML-predicted churn_risk_score + updated loyalty_segment)
  2. check_churn_risk        -> builds the feature vector and calls the churn-risk-scorer endpoint
  3. query_support_history   -> recent tickets from loyalty_silver.cleaned_support_tickets
  4. generate_retention_offer-> rule-based personalized offer catalog
  5. save_recommendation     -> registers the recommendation for persistence in Lakebase

Lakebase persistence (loyalty-ops / loyalty_ops schema):
  Every predict() call returns a structured interaction record in
  custom_outputs["lakebase_record"] (conversation + tool logs + recommendation).
  lakebase_writer.persist_interaction() writes it to agent_conversations,
  agent_tool_logs and customer_recommendations. It runs as the caller (app / notebook) or
  as a scheduled sync over the endpoint's inference table, so the endpoint needs no DB credentials.
"""

import json
import re
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Generator

import mlflow
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.sql import StatementParameterListItem, StatementState
from mlflow.entities import SpanType
from mlflow.pyfunc import ResponsesAgent
from mlflow.types.responses import (
    ResponsesAgentRequest,
    ResponsesAgentResponse,
    ResponsesAgentStreamEvent,
)

# ── Configuration ────────────────────────────────────────────────────────────────
LLM_ENDPOINT = "databricks-claude-sonnet-4-6"
CHURN_ENDPOINT = "churn-risk-scorer"
WAREHOUSE_ID = "57b12637b3036c51"  # meridian-loyalty-wh (project warehouse)
CATALOG = "cmegdemos_catalog"

# lookup_customer reads the ML-scored table, NOT the dim_customers MV
SCORED_CUSTOMERS_TABLE = f"{CATALOG}.loyalty_gold.dim_customers_scored"
HEALTH_TABLE = f"{CATALOG}.loyalty_gold.fct_customer_health"
TICKETS_TABLE = f"{CATALOG}.loyalty_silver.cleaned_support_tickets"
RECOMMENDATIONS_TABLE = f"{CATALOG}.loyalty_gold.customer_recommendations"

MAX_ITERATIONS = 10

SYSTEM_PROMPT = (
    "You are a customer loyalty specialist for Meridian Wireless. You help support reps "
    "understand customer health, identify churn risk, and recommend personalized retention "
    "strategies. Always look up the customer first, check their churn risk, review their "
    "support history, and then provide a recommendation. Be concise and action-oriented."
)

# Must match the one-hot columns the churn model was trained on
PLAN_TIERS = ["Basic", "Enterprise", "Family", "Premium"]
REGIONS = ["Midwest", "Northeast", "Southeast", "Southwest", "West"]
PLAN_PRICING = {"Basic": 39, "Premium": 79, "Family": 99, "Enterprise": 149}
UPGRADE_PATH = {"Basic": "Premium", "Premium": "Family", "Family": "Enterprise", "Enterprise": None}

_w: WorkspaceClient | None = None


def _ws() -> WorkspaceClient:
    global _w
    if _w is None:
        _w = WorkspaceClient()
    return _w


def _sql(statement: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Run a parameterized statement on the SQL warehouse and return rows as dicts."""
    w = _ws()
    resp = w.statement_execution.execute_statement(
        warehouse_id=WAREHOUSE_ID,
        statement=statement,
        parameters=[StatementParameterListItem(name=k, value=str(v)) for k, v in (params or {}).items()],
        wait_timeout="30s",
    )
    while resp.status.state in (StatementState.PENDING, StatementState.RUNNING):
        time.sleep(1)
        resp = w.statement_execution.get_statement(resp.statement_id)
    if resp.status.state != StatementState.SUCCEEDED:
        err = resp.status.error.message if resp.status.error else str(resp.status.state)
        raise RuntimeError(f"SQL failed: {err}")
    if not resp.manifest or not resp.manifest.schema or not resp.manifest.schema.columns:
        return []
    cols = [c.name for c in resp.manifest.schema.columns]
    rows = (resp.result.data_array if resp.result else None) or []
    return [dict(zip(cols, r)) for r in rows]


def _f(v, default=None):
    try:
        return float(v) if v is not None else default
    except (TypeError, ValueError):
        return default


# ── Tools ───────────────────────────────────────────────────────────────────────
@mlflow.trace(span_type=SpanType.TOOL)
def lookup_customer(customer_id: str) -> dict:
    """Profile + ML-scored churn risk/segment from dim_customers_scored, plus a 30-day health snapshot."""
    rows = _sql(
        f"""
        SELECT customer_id, first_name, last_name, plan_tier, region, signup_date,
               ROUND(lifetime_value, 2) AS lifetime_value, churn_risk_score, loyalty_segment,
               last_interaction_date
        FROM {SCORED_CUSTOMERS_TABLE}
        WHERE customer_id = :cid
        """,
        {"cid": customer_id},
    )
    if not rows:
        return {"found": False, "customer_id": customer_id, "message": "Customer not found."}
    profile = rows[0]
    health = _sql(
        f"""
        SELECT ROUND(AVG(nps_score), 1) AS nps_last_30d,
               ROUND(AVG(usage_hours), 2) AS usage_hours_last_30d,
               ROUND(AVG(sentiment_score), 2) AS sentiment_last_30d,
               ROUND(AVG(monthly_spend), 2) AS monthly_spend_last_30d,
               MAX(support_tickets_open) AS max_open_tickets_last_30d
        FROM {HEALTH_TABLE}
        WHERE customer_id = :cid
          AND date >= date_sub((SELECT MAX(date) FROM {HEALTH_TABLE}), 30)
        """,
        {"cid": customer_id},
    )
    profile["recent_health"] = health[0] if health else {}
    profile["found"] = True
    profile["source_table"] = SCORED_CUSTOMERS_TABLE
    return profile


def _build_features(customer_id: str) -> dict | None:
    """Recreate the exact training feature vector (see churn model notebook)."""
    rows = _sql(
        f"""
        WITH b AS (SELECT MIN(date) AS dmin, MAX(date) AS dmax FROM {HEALTH_TABLE}),
        h AS (SELECT * FROM {HEALTH_TABLE} WHERE customer_id = :cid),
        agg AS (
          SELECT AVG(nps_score) AS avg_nps,
                 MAX(support_tickets_open) AS max_support_tickets_open,
                 AVG(days_since_last_interaction) AS avg_days_since_last_interaction,
                 AVG(monthly_spend) AS avg_monthly_spend,
                 AVG(usage_hours) AS avg_usage_hours,
                 AVG(CASE WHEN h.date <= date_add(b.dmin, 30) THEN usage_hours END) AS usage_early,
                 AVG(CASE WHEN h.date >= date_sub(b.dmax, 30) THEN usage_hours END) AS usage_late,
                 AVG(CASE WHEN h.date <= date_add(b.dmin, 30) THEN nps_score END) AS nps_early,
                 AVG(CASE WHEN h.date >= date_sub(b.dmax, 30) THEN nps_score END) AS nps_late
          FROM h CROSS JOIN b
        )
        SELECT c.lifetime_value, c.plan_tier, c.region, agg.*
        FROM {SCORED_CUSTOMERS_TABLE} c CROSS JOIN agg
        WHERE c.customer_id = :cid
        """,
        {"cid": customer_id},
    )
    if not rows:
        return None
    r = rows[0]
    ue, ul, ne, nl = (_f(r["usage_early"]), _f(r["usage_late"]), _f(r["nps_early"]), _f(r["nps_late"]))
    feats = {
        "lifetime_value": _f(r["lifetime_value"], 0.0),
        "avg_nps": _f(r["avg_nps"]),
        "max_support_tickets_open": int(_f(r["max_support_tickets_open"], 0)),
        "avg_days_since_last_interaction": _f(r["avg_days_since_last_interaction"]),
        "avg_monthly_spend": _f(r["avg_monthly_spend"]),
        "avg_usage_hours": _f(r["avg_usage_hours"]),
        "usage_hours_trend": (ul - ue) if ue is not None and ul is not None else None,
        "nps_trend": (nl - ne) if ne is not None and nl is not None else None,
    }
    for p in PLAN_TIERS:
        feats[f"plan_{p}"] = r["plan_tier"] == p
    for g in REGIONS:
        feats[f"region_{g}"] = r["region"] == g
    return feats


@mlflow.trace(span_type=SpanType.TOOL)
def check_churn_risk(customer_id: str) -> dict:
    """Score the customer in real time via the churn-risk-scorer serving endpoint."""
    feats = _build_features(customer_id)
    if feats is None:
        return {"customer_id": customer_id, "error": "Customer not found."}
    resp = _ws().serving_endpoints.query(name=CHURN_ENDPOINT, dataframe_records=[feats])
    score = round(float(resp.predictions[0]), 4)
    if score > 0.7:
        band, segment = "HIGH", "Churning"
    elif score > 0.4:
        band, segment = "MEDIUM", "At_Risk"
    else:
        band, segment = "LOW", "Low risk"
    drivers = {
        k: (round(v, 2) if isinstance(v, float) else v)
        for k, v in feats.items()
        if k in ("avg_nps", "nps_trend", "avg_usage_hours", "usage_hours_trend",
                 "max_support_tickets_open", "avg_days_since_last_interaction")
    }
    return {
        "customer_id": customer_id,
        "churn_risk_score": score,
        "risk_band": band,
        "implied_segment": segment,
        "key_signals": drivers,
        "scored_by": CHURN_ENDPOINT,
    }


@mlflow.trace(span_type=SpanType.TOOL)
def query_support_history(customer_id: str, limit: int = 5) -> dict:
    """Most recent support tickets plus a category summary."""
    limit = max(1, min(int(limit), 20))
    tickets = _sql(
        f"""
        SELECT ticket_id, created_at, category, priority, description, resolution, resolved_at
        FROM {TICKETS_TABLE}
        WHERE customer_id = :cid
        ORDER BY created_at DESC
        LIMIT {limit}
        """,
        {"cid": customer_id},
    )
    summary = _sql(
        f"""
        SELECT category, COUNT(*) AS tickets,
               SUM(CASE WHEN resolved_at IS NULL THEN 1 ELSE 0 END) AS open_tickets
        FROM {TICKETS_TABLE}
        WHERE customer_id = :cid
        GROUP BY category ORDER BY tickets DESC
        """,
        {"cid": customer_id},
    )
    return {"customer_id": customer_id, "recent_tickets": tickets, "category_summary": summary}


@mlflow.trace(span_type=SpanType.TOOL)
def generate_retention_offer(customer_id: str, churn_risk_score: float) -> dict:
    """Rule-based personalized offer using plan tier, LTV, risk, and top ticket category."""
    score = float(churn_risk_score)
    prof = _sql(
        f"SELECT plan_tier, lifetime_value, loyalty_segment FROM {SCORED_CUSTOMERS_TABLE} WHERE customer_id = :cid",
        {"cid": customer_id},
    )
    if not prof:
        return {"customer_id": customer_id, "error": "Customer not found."}
    plan = prof[0]["plan_tier"]
    ltv = _f(prof[0]["lifetime_value"], 0.0)
    price = PLAN_PRICING.get(plan, 59)
    top = _sql(
        f"""
        SELECT category FROM {TICKETS_TABLE}
        WHERE customer_id = :cid AND created_at >= current_timestamp() - INTERVAL 90 DAYS
        GROUP BY category ORDER BY COUNT(*) DESC LIMIT 1
        """,
        {"cid": customer_id},
    )
    top_issue = top[0]["category"] if top else None

    components = []
    if score > 0.7:
        tier, discount, months = "save_the_customer", 0.25, 3
        components.append(f"{int(discount*100)}% off the {plan} plan for {months} months")
        upgrade = UPGRADE_PATH.get(plan)
        if upgrade:
            components.append(f"Complimentary upgrade to {upgrade} for 6 months at the {plan} price")
        else:
            components.append("Dedicated account manager and priority support line")
        components.append("Retention specialist callback within 24 hours")
    elif score > 0.4:
        tier, discount, months = "proactive_retention", 0.15, 3
        components.append(f"{int(discount*100)}% off the {plan} plan for {months} months")
        components.append("Bonus 10GB high-speed data per month for 6 months")
    else:
        tier, discount, months = "loyalty_reward", 0.0, 0
        components.append("5,000 Meridian Rewards points")
        components.append("Early access to new device launches")

    issue_fixes = {
        "billing": "Free bill review with a $20 courtesy credit",
        "technical": "Priority tech support + free in-store device diagnostic",
        "complaint": "Escalate open complaint to a senior agent and apply a $25 goodwill credit",
        "cancellation_request": "Route to retention desk immediately; waive early-termination review fee",
        "service_change": "Free plan-fit consultation to right-size the plan",
    }
    if top_issue in issue_fixes:
        components.append(issue_fixes[top_issue])

    monthly_discount = round(price * discount, 2)
    est_cost = round(monthly_discount * months + (25 if top_issue == "complaint" else 20 if top_issue == "billing" else 0), 2)
    return {
        "customer_id": customer_id,
        "offer_id": f"OFR-{uuid.uuid4().hex[:8].upper()}",
        "offer_tier": tier,
        "plan_tier": plan,
        "plan_monthly_price": price,
        "components": components,
        "monthly_discount_usd": monthly_discount,
        "duration_months": months,
        "estimated_cost_usd": est_cost,
        "customer_lifetime_value_usd": round(ltv, 2),
        "top_recent_issue": top_issue,
        "churn_risk_score": score,
    }


@mlflow.trace(span_type=SpanType.TOOL)
def save_recommendation(customer_id: str, offer_details: str) -> dict:
    """Register the recommendation; it is written to Lakebase customer_recommendations
    (status 'pending') from the interaction record."""
    rec_id = f"REC-{uuid.uuid4().hex[:10].upper()}"
    return {
        "saved": True,
        "recommendation_id": rec_id,
        "customer_id": customer_id,
        "status": "pending",
        "store": "lakebase:loyalty-ops/loyalty_ops.customer_recommendations",
    }


TOOLS: dict[str, Callable[..., dict]] = {
    "lookup_customer": lookup_customer,
    "check_churn_risk": check_churn_risk,
    "query_support_history": query_support_history,
    "generate_retention_offer": generate_retention_offer,
    "save_recommendation": save_recommendation,
}

_CID = {"type": "string", "description": "Customer ID in the format C-XXXX, e.g. C-0042"}
TOOL_SPECS = [
    {"type": "function", "function": {
        "name": "lookup_customer",
        "description": "Look up a customer's profile, ML-scored churn_risk_score and loyalty_segment (from dim_customers_scored), and 30-day health snapshot. Always call this first.",
        "parameters": {"type": "object", "properties": {"customer_id": _CID}, "required": ["customer_id"]}}},
    {"type": "function", "function": {
        "name": "check_churn_risk",
        "description": "Get a real-time churn probability (0-1) from the churn-risk-scorer ML model, with risk band and key signals.",
        "parameters": {"type": "object", "properties": {"customer_id": _CID}, "required": ["customer_id"]}}},
    {"type": "function", "function": {
        "name": "query_support_history",
        "description": "Get the customer's most recent support tickets and a per-category ticket summary.",
        "parameters": {"type": "object", "properties": {
            "customer_id": _CID,
            "limit": {"type": "integer", "description": "Number of recent tickets (default 5, max 20)"}},
            "required": ["customer_id"]}}},
    {"type": "function", "function": {
        "name": "generate_retention_offer",
        "description": "Generate a personalized retention offer from the customer's plan, value, recent issues, and churn risk score.",
        "parameters": {"type": "object", "properties": {
            "customer_id": _CID,
            "churn_risk_score": {"type": "number", "description": "Churn probability from check_churn_risk"}},
            "required": ["customer_id", "churn_risk_score"]}}},
    {"type": "function", "function": {
        "name": "save_recommendation",
        "description": "Save the final recommended retention offer for the customer so the support team can action it.",
        "parameters": {"type": "object", "properties": {
            "customer_id": _CID,
            "offer_details": {"type": "string", "description": "JSON or concise text describing the recommended offer"}},
            "required": ["customer_id", "offer_details"]}}},
]


# ── Agent ───────────────────────────────────────────────────────────────────────
class LoyaltyAgent(ResponsesAgent):
    def __init__(self):
        self._client = None

    @property
    def client(self):
        if self._client is None:
            self._client = _ws().serving_endpoints.get_open_ai_client()
        return self._client

    @mlflow.trace(span_type=SpanType.TOOL)
    def _execute_tool(self, name: str, arguments: str, rec: "InteractionRecorder | None" = None) -> str:
        called_at, t0 = _now(), time.perf_counter()
        args: dict = {}
        try:
            if name not in TOOLS:
                raise ValueError(f"Unknown tool {name}")
            args = json.loads(arguments or "{}")
            out = TOOLS[name](**args)
            status, err = "success", None
        except Exception as e:
            out = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
            status, err = "error", out["error"]
        if rec is not None:
            rec.log_tool(name, args, out, status, err, int((time.perf_counter() - t0) * 1000), called_at)
        return json.dumps(out, default=str)

    def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
        rec = InteractionRecorder(request)
        outputs = []
        try:
            for event in self._run(request, rec):
                if event.type == "response.output_item.done":
                    outputs.append(event.item)
        except Exception as e:
            rec.finish(response=None, status="failed", error=f"{type(e).__name__}: {str(e)[:300]}")
            raise
        custom = dict(request.custom_inputs or {})
        custom["lakebase_record"] = rec.to_dict()
        return ResponsesAgentResponse(output=outputs, custom_outputs=custom)

    def predict_stream(self, request: ResponsesAgentRequest) -> Generator[ResponsesAgentStreamEvent, None, None]:
        yield from self._run(request, InteractionRecorder(request))

    def _run(self, request: ResponsesAgentRequest, rec: "InteractionRecorder") -> Generator[ResponsesAgentStreamEvent, None, None]:
        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages += self.prep_msgs_for_cc_llm([i.model_dump() for i in request.input])

        for _ in range(MAX_ITERATIONS):
            resp = self.client.chat.completions.create(
                model=LLM_ENDPOINT, messages=messages, tools=TOOL_SPECS, max_tokens=2000
            )
            msg = resp.choices[0].message
            if msg.tool_calls:
                messages.append({
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {"id": tc.id, "type": "function",
                         "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                        for tc in msg.tool_calls
                    ],
                })
                for tc in msg.tool_calls:
                    yield ResponsesAgentStreamEvent(
                        type="response.output_item.done",
                        item=self.create_function_call_item(
                            id=str(uuid.uuid4()), call_id=tc.id,
                            name=tc.function.name, arguments=tc.function.arguments,
                        ),
                    )
                    result = self._execute_tool(tc.function.name, tc.function.arguments, rec)
                    messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})
                    yield ResponsesAgentStreamEvent(
                        type="response.output_item.done",
                        item=self.create_function_call_output_item(call_id=tc.id, output=result),
                    )
                continue
            rec.finish(response=msg.content or "", status="completed")
            yield ResponsesAgentStreamEvent(
                type="response.output_item.done",
                item=self.create_text_output_item(text=msg.content or "", id=str(uuid.uuid4())),
            )
            return

        fallback = "I reached the maximum number of steps. Please refine the request."
        rec.finish(response=fallback, status="failed", error="max_iterations")
        yield ResponsesAgentStreamEvent(
            type="response.output_item.done",
            item=self.create_text_output_item(text=fallback, id=str(uuid.uuid4())),
        )


# ── Interaction record for Lakebase ──────────────────────────────────────────────
def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


_CID_RE = re.compile(r"\bC-\d{4}\b", re.IGNORECASE)


class InteractionRecorder:
    """Collects everything needed for agent_conversations / agent_tool_logs / customer_recommendations."""

    def __init__(self, request: ResponsesAgentRequest):
        ci = request.custom_inputs or {}
        user_msgs = []
        for item in request.input:
            d = item.model_dump() if hasattr(item, "model_dump") else dict(item)
            if d.get("role") == "user":
                c = d.get("content")
                user_msgs.append(c if isinstance(c, str) else " ".join(
                    p.get("text", "") for p in (c or []) if isinstance(p, dict)))
        self.user_message = user_msgs[-1] if user_msgs else ""
        m = _CID_RE.search(self.user_message)
        self.conversation = {
            "conversation_id": ci.get("conversation_id") or str(uuid.uuid4()),
            "customer_id": m.group(0).upper() if m else None,
            "rep_id": ci.get("rep_id"),
            "started_at": _now(),
            "ended_at": None,
            "user_message": self.user_message,
            "agent_response": None,
            "churn_risk_score": None,
            "loyalty_segment": None,
            "status": "in_progress",
            "outcome": None,
            "turn_count": len(user_msgs) or 1,
            "endpoint_name": "loyalty-agent",
            "error": None,
        }
        self.tool_logs: list[dict] = []
        self.recommendations: list[dict] = []
        self._last_offer: dict | None = None

    def log_tool(self, name, args, output, status, error, latency_ms, called_at):
        conv = self.conversation
        if isinstance(args, dict) and args.get("customer_id") and not conv["customer_id"]:
            conv["customer_id"] = str(args["customer_id"]).upper()
        if status == "success" and isinstance(output, dict):
            if name == "lookup_customer" and output.get("found"):
                conv["loyalty_segment"] = output.get("loyalty_segment")
            elif name == "check_churn_risk" and "churn_risk_score" in output:
                conv["churn_risk_score"] = output["churn_risk_score"]
            elif name == "generate_retention_offer" and "offer_id" in output:
                self._last_offer = output
            elif name == "save_recommendation" and output.get("saved"):
                details = args.get("offer_details")
                try:
                    details = json.loads(details) if isinstance(details, str) else details
                except (TypeError, ValueError):
                    details = {"text": details}
                if not isinstance(details, dict):
                    details = {"text": str(details)}
                offer = self._last_offer or {}
                merged = {**offer, **details}
                self.recommendations.append({
                    "recommendation_id": output["recommendation_id"],
                    "conversation_id": conv["conversation_id"],
                    "customer_id": str(args.get("customer_id") or conv["customer_id"]).upper(),
                    "offer_id": merged.get("offer_id"),
                    "offer_tier": merged.get("offer_tier"),
                    "offer_details": merged,
                    "churn_risk_score": merged.get("churn_risk_score", conv["churn_risk_score"]),
                    "estimated_cost_usd": merged.get("estimated_cost_usd"),
                    "status": "pending",
                    "created_at": called_at,
                })
        self.tool_logs.append({
            "conversation_id": conv["conversation_id"],
            "call_order": len(self.tool_logs) + 1,
            "tool_name": name,
            "arguments": args,
            "output": output,
            "status": status,
            "error_message": error,
            "latency_ms": latency_ms,
            "called_at": called_at,
        })

    def finish(self, response, status, error=None):
        conv = self.conversation
        conv["ended_at"] = _now()
        conv["agent_response"] = response
        conv["status"] = status
        conv["error"] = error
        if status != "completed":
            conv["outcome"] = "error"
        elif self.recommendations:
            conv["outcome"] = "offer_made"
        else:
            conv["outcome"] = "info_only"

    def to_dict(self) -> dict:
        return {"conversation": self.conversation, "tool_logs": self.tool_logs,
                "recommendations": self.recommendations}


mlflow.openai.autolog()
AGENT = LoyaltyAgent()
mlflow.models.set_model(AGENT)
