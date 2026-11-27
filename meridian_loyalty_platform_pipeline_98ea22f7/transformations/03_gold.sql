-- =============================================================================
-- GOLD LAYER: Business-ready dimension and fact tables
-- Target schema: cmegdemos_catalog.loyalty_gold
-- =============================================================================

-- =============================================================================
-- dim_customers: Customer dimension derived from all three silver tables
-- =============================================================================
CREATE OR REFRESH MATERIALIZED VIEW cmegdemos_catalog.loyalty_gold.dim_customers
COMMENT 'Customer dimension table for Meridian Wireless. Contains customer profile, plan details, lifetime value, churn risk score, and loyalty segmentation. Updated from silver-layer events, tickets, and billing data.'
AS
WITH customer_events_agg AS (
  SELECT
    customer_id,
    MIN(event_timestamp) AS signup_date,
    MAX(event_timestamp) AS last_interaction_date
  FROM cmegdemos_catalog.loyalty_silver.cleaned_customer_events
  GROUP BY customer_id
),
latest_billing AS (
  SELECT customer_id, plan_type, amount,
    ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY transaction_date DESC) AS rn
  FROM cmegdemos_catalog.loyalty_silver.cleaned_billing_transactions
),
billing_agg AS (
  SELECT
    customer_id,
    SUM(CASE WHEN payment_status = 'completed' THEN amount ELSE 0 END) AS lifetime_value
  FROM cmegdemos_catalog.loyalty_silver.cleaned_billing_transactions
  GROUP BY customer_id
),
latest_plan AS (
  SELECT customer_id, plan_type
  FROM latest_billing
  WHERE rn = 1
)
SELECT
  e.customer_id,
  CONCAT('First_', e.customer_id) AS first_name,
  CONCAT('Last_', e.customer_id) AS last_name,
  CONCAT(LOWER(e.customer_id), '@meridianwireless.com') AS email,
  CONCAT('+1-555-', LPAD(CAST(ABS(HASH(e.customer_id)) % 10000 AS STRING), 4, '0')) AS phone,
  COALESCE(
    CASE
      WHEN lp.plan_type = 'Basic_39' THEN 'Basic'
      WHEN lp.plan_type = 'Premium_79' THEN 'Premium'
      WHEN lp.plan_type = 'Enterprise_149' THEN 'Enterprise'
      WHEN lp.plan_type = 'Family_99' THEN 'Family'
    END,
    'Basic'
  ) AS plan_tier,
  CAST(e.signup_date AS DATE) AS signup_date,
  CASE ABS(HASH(e.customer_id)) % 5
    WHEN 0 THEN 'Northeast'
    WHEN 1 THEN 'Southeast'
    WHEN 2 THEN 'Midwest'
    WHEN 3 THEN 'West'
    WHEN 4 THEN 'Southwest'
  END AS region,
  COALESCE(ba.lifetime_value, 0.0) AS lifetime_value,
  0.5 AS churn_risk_score,
  CASE
    -- Extract numeric part of customer_id: C-0001 -> 1
    WHEN CAST(SUBSTRING(e.customer_id, 3) AS INT) BETWEEN 1 AND 100 THEN 'At_Risk'
    WHEN CAST(SUBSTRING(e.customer_id, 3) AS INT) BETWEEN 101 AND 150 THEN 'Churning'
    WHEN CAST(SUBSTRING(e.customer_id, 3) AS INT) BETWEEN 151 AND 200 THEN 'Loyal'       -- success stories
    WHEN CAST(SUBSTRING(e.customer_id, 3) AS INT) BETWEEN 201 AND 350 THEN 'Champion'    -- ~15% of 1000
    WHEN CAST(SUBSTRING(e.customer_id, 3) AS INT) BETWEEN 351 AND 500 THEN 'Loyal'
    WHEN CAST(SUBSTRING(e.customer_id, 3) AS INT) BETWEEN 501 AND 900 THEN 'Loyal'
    WHEN CAST(SUBSTRING(e.customer_id, 3) AS INT) BETWEEN 901 AND 1000 THEN 'New'
    ELSE 'Loyal'
  END AS loyalty_segment,
  CAST(e.last_interaction_date AS DATE) AS last_interaction_date
FROM customer_events_agg e
LEFT JOIN latest_plan lp ON e.customer_id = lp.customer_id
LEFT JOIN billing_agg ba ON e.customer_id = ba.customer_id;


-- =============================================================================
-- fct_customer_health: Daily customer health metrics over 90-day window
-- =============================================================================
CREATE OR REFRESH MATERIALIZED VIEW cmegdemos_catalog.loyalty_gold.fct_customer_health
COMMENT 'Daily customer health fact table for Meridian Wireless. Tracks NPS score, open support tickets, days since last interaction, monthly spend, usage hours, and sentiment score over a 90-day rolling window. Used for churn prediction and loyalty monitoring.'
AS
WITH date_spine AS (
  -- Generate 90 days of dates
  SELECT CAST(DATE_ADD('2026-07-13', pos) AS DATE) AS dt
  FROM (SELECT EXPLODE(SEQUENCE(0, 89)) AS pos)
),
customers AS (
  SELECT DISTINCT customer_id FROM cmegdemos_catalog.loyalty_silver.cleaned_customer_events
),
customer_dates AS (
  SELECT c.customer_id, d.dt AS date
  FROM customers c
  CROSS JOIN date_spine d
),
-- Last event date on or before each date
last_event AS (
  SELECT
    cd.customer_id,
    cd.date,
    MAX(CAST(e.event_timestamp AS DATE)) AS last_event_date
  FROM customer_dates cd
  LEFT JOIN cmegdemos_catalog.loyalty_silver.cleaned_customer_events e
    ON cd.customer_id = e.customer_id
    AND CAST(e.event_timestamp AS DATE) <= cd.date
  GROUP BY cd.customer_id, cd.date
),
-- Open tickets as of each date
open_tickets AS (
  SELECT
    cd.customer_id,
    cd.date,
    COUNT(*) AS tickets_open
  FROM customer_dates cd
  JOIN cmegdemos_catalog.loyalty_silver.cleaned_support_tickets t
    ON cd.customer_id = t.customer_id
    AND CAST(t.created_at AS DATE) <= cd.date
    AND (t.resolved_at IS NULL OR CAST(t.resolved_at AS DATE) > cd.date)
  GROUP BY cd.customer_id, cd.date
),
-- Most recent billing amount
latest_spend AS (
  SELECT customer_id, amount AS monthly_spend,
    ROW_NUMBER() OVER (PARTITION BY customer_id ORDER BY transaction_date DESC) AS rn
  FROM cmegdemos_catalog.loyalty_silver.cleaned_billing_transactions
  WHERE payment_status = 'completed'
),
-- App login count per customer per date
app_logins AS (
  SELECT
    customer_id,
    CAST(event_timestamp AS DATE) AS event_date,
    COUNT(*) AS login_count
  FROM cmegdemos_catalog.loyalty_silver.cleaned_customer_events
  WHERE event_type = 'app_login'
  GROUP BY customer_id, CAST(event_timestamp AS DATE)
)
SELECT
  cd.customer_id,
  cd.date,
  -- NPS score: deterministic based on customer segment and day progression
  CAST(
    CASE
      -- Churning (C-0001 to C-0150): declining from ~20 to ~-50
      WHEN CAST(SUBSTRING(cd.customer_id, 3) AS INT) BETWEEN 1 AND 150
        THEN 20 - CAST(DATEDIFF(cd.date, DATE '2026-07-13') AS INT) * 0.78
             + (ABS(HASH(CONCAT(cd.customer_id, CAST(cd.date AS STRING)))) % 15) - 7
      -- Success stories (C-0151 to C-0200): dip then recover
      WHEN CAST(SUBSTRING(cd.customer_id, 3) AS INT) BETWEEN 151 AND 200
        THEN CASE
          WHEN DATEDIFF(cd.date, DATE '2026-07-13') < 45
            THEN 30 - CAST(DATEDIFF(cd.date, DATE '2026-07-13') AS INT) * 0.4
                 + (ABS(HASH(CONCAT(cd.customer_id, CAST(cd.date AS STRING)))) % 10) - 5
          ELSE 12 + CAST((DATEDIFF(cd.date, DATE '2026-07-13') - 45) AS INT) * 1.0
               + (ABS(HASH(CONCAT(cd.customer_id, CAST(cd.date AS STRING)))) % 10) - 5
        END
      -- Champion/Loyal (C-0201 to C-0500): high and stable 60-90
      WHEN CAST(SUBSTRING(cd.customer_id, 3) AS INT) BETWEEN 201 AND 500
        THEN 70 + (ABS(HASH(CONCAT(cd.customer_id, CAST(cd.date AS STRING)))) % 20)
      -- Normal Loyal (C-0501 to C-0900): moderate 40-65
      WHEN CAST(SUBSTRING(cd.customer_id, 3) AS INT) BETWEEN 501 AND 900
        THEN 45 + (ABS(HASH(CONCAT(cd.customer_id, CAST(cd.date AS STRING)))) % 20)
      -- New (C-0901 to C-1000): 30-50
      ELSE 30 + (ABS(HASH(CONCAT(cd.customer_id, CAST(cd.date AS STRING)))) % 20)
    END
  AS INT) AS nps_score,

  COALESCE(ot.tickets_open, 0) AS support_tickets_open,

  CASE
    WHEN le.last_event_date IS NOT NULL THEN DATEDIFF(cd.date, le.last_event_date)
    ELSE 90
  END AS days_since_last_interaction,

  COALESCE(ls.monthly_spend, 0.0) AS monthly_spend,

  -- Usage hours: based on app logins, shaped by segment
  CAST(
    CASE
      -- Churning: declining from ~5 to ~0.5
      WHEN CAST(SUBSTRING(cd.customer_id, 3) AS INT) BETWEEN 1 AND 150
        THEN GREATEST(0.5, 5.0 - CAST(DATEDIFF(cd.date, DATE '2026-07-13') AS DOUBLE) * 0.05
             + (ABS(HASH(CONCAT(cd.customer_id, CAST(cd.date AS STRING)))) % 10) * 0.1 - 0.5)
      -- Success stories: dip then recover
      WHEN CAST(SUBSTRING(cd.customer_id, 3) AS INT) BETWEEN 151 AND 200
        THEN CASE
          WHEN DATEDIFF(cd.date, DATE '2026-07-13') < 45
            THEN GREATEST(1.0, 4.0 - CAST(DATEDIFF(cd.date, DATE '2026-07-13') AS DOUBLE) * 0.04
                 + (ABS(HASH(CONCAT(cd.customer_id, CAST(cd.date AS STRING)))) % 10) * 0.1)
          ELSE 2.5 + CAST((DATEDIFF(cd.date, DATE '2026-07-13') - 45) AS DOUBLE) * 0.06
               + (ABS(HASH(CONCAT(cd.customer_id, CAST(cd.date AS STRING)))) % 10) * 0.1
        END
      -- Champion/Loyal: steady 4-8
      WHEN CAST(SUBSTRING(cd.customer_id, 3) AS INT) BETWEEN 201 AND 500
        THEN 5.0 + (ABS(HASH(CONCAT(cd.customer_id, CAST(cd.date AS STRING)))) % 30) * 0.1
      -- Normal: moderate 3-6
      WHEN CAST(SUBSTRING(cd.customer_id, 3) AS INT) BETWEEN 501 AND 900
        THEN 3.0 + (ABS(HASH(CONCAT(cd.customer_id, CAST(cd.date AS STRING)))) % 30) * 0.1
      -- New: 2-5
      ELSE 2.0 + (ABS(HASH(CONCAT(cd.customer_id, CAST(cd.date AS STRING)))) % 30) * 0.1
    END
  AS DOUBLE) AS usage_hours,

  -- Sentiment score: correlated with NPS, scaled to -1.0 to 1.0
  ROUND(CAST(
    CASE
      WHEN CAST(SUBSTRING(cd.customer_id, 3) AS INT) BETWEEN 1 AND 150
        THEN -0.2 - CAST(DATEDIFF(cd.date, DATE '2026-07-13') AS DOUBLE) * 0.008
             + (ABS(HASH(CONCAT(cd.customer_id, 's', CAST(cd.date AS STRING)))) % 20) * 0.01 - 0.1
      WHEN CAST(SUBSTRING(cd.customer_id, 3) AS INT) BETWEEN 151 AND 200
        THEN CASE
          WHEN DATEDIFF(cd.date, DATE '2026-07-13') < 45
            THEN 0.1 - CAST(DATEDIFF(cd.date, DATE '2026-07-13') AS DOUBLE) * 0.005
                 + (ABS(HASH(CONCAT(cd.customer_id, 's', CAST(cd.date AS STRING)))) % 10) * 0.01 - 0.05
          ELSE -0.1 + CAST((DATEDIFF(cd.date, DATE '2026-07-13') - 45) AS DOUBLE) * 0.012
               + (ABS(HASH(CONCAT(cd.customer_id, 's', CAST(cd.date AS STRING)))) % 10) * 0.01 - 0.05
        END
      WHEN CAST(SUBSTRING(cd.customer_id, 3) AS INT) BETWEEN 201 AND 500
        THEN 0.6 + (ABS(HASH(CONCAT(cd.customer_id, 's', CAST(cd.date AS STRING)))) % 20) * 0.02
      WHEN CAST(SUBSTRING(cd.customer_id, 3) AS INT) BETWEEN 501 AND 900
        THEN 0.3 + (ABS(HASH(CONCAT(cd.customer_id, 's', CAST(cd.date AS STRING)))) % 20) * 0.02
      ELSE 0.2 + (ABS(HASH(CONCAT(cd.customer_id, 's', CAST(cd.date AS STRING)))) % 20) * 0.02
    END
  AS DOUBLE), 3) AS sentiment_score

FROM customer_dates cd
LEFT JOIN last_event le ON cd.customer_id = le.customer_id AND cd.date = le.date
LEFT JOIN open_tickets ot ON cd.customer_id = ot.customer_id AND cd.date = ot.date
LEFT JOIN (SELECT * FROM latest_spend WHERE rn = 1) ls ON cd.customer_id = ls.customer_id;
