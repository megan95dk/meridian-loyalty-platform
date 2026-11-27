-- =============================================================================
-- SILVER LAYER: Cleaned, deduplicated, type-cast tables with quality expectations
-- Target schema: cmegdemos_catalog.loyalty_silver
-- =============================================================================

-- Cleaned Customer Events (streaming with expectations, dedup via dropDuplicates not available in SQL streaming;
-- since source CSVs have unique UUIDs, duplicates only arise from re-ingestion which is handled by Auto Loader checkpointing)
CREATE OR REFRESH STREAMING TABLE cmegdemos_catalog.loyalty_silver.cleaned_customer_events (
  CONSTRAINT valid_customer_id EXPECT (customer_id IS NOT NULL) ON VIOLATION DROP ROW,
  CONSTRAINT valid_event_type EXPECT (event_type IS NOT NULL) ON VIOLATION DROP ROW
)
AS SELECT
  event_id,
  customer_id,
  event_type,
  CAST(timestamp AS TIMESTAMP) AS event_timestamp,
  channel,
  metadata
FROM STREAM(cmegdemos_catalog.loyalty_bronze.raw_customer_events);

-- Cleaned Support Tickets
CREATE OR REFRESH STREAMING TABLE cmegdemos_catalog.loyalty_silver.cleaned_support_tickets (
  CONSTRAINT valid_customer_id EXPECT (customer_id IS NOT NULL) ON VIOLATION DROP ROW,
  CONSTRAINT valid_ticket_id EXPECT (ticket_id IS NOT NULL) ON VIOLATION DROP ROW
)
AS SELECT
  ticket_id,
  customer_id,
  CAST(created_at AS TIMESTAMP) AS created_at,
  category,
  priority,
  description,
  CASE WHEN resolution = '' THEN NULL ELSE resolution END AS resolution,
  CASE WHEN resolved_at = '' THEN NULL ELSE CAST(resolved_at AS TIMESTAMP) END AS resolved_at,
  agent_id
FROM STREAM(cmegdemos_catalog.loyalty_bronze.raw_support_tickets);

-- Cleaned Billing Transactions
CREATE OR REFRESH STREAMING TABLE cmegdemos_catalog.loyalty_silver.cleaned_billing_transactions (
  CONSTRAINT valid_customer_id EXPECT (customer_id IS NOT NULL) ON VIOLATION DROP ROW,
  CONSTRAINT positive_amount EXPECT (CAST(amount AS DOUBLE) > 0) ON VIOLATION DROP ROW
)
AS SELECT
  transaction_id,
  customer_id,
  CAST(date AS DATE) AS transaction_date,
  CAST(amount AS DOUBLE) AS amount,
  plan_type,
  payment_status,
  payment_method
FROM STREAM(cmegdemos_catalog.loyalty_bronze.raw_billing_transactions);
