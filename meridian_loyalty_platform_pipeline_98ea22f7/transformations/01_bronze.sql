-- =============================================================================
-- BRONZE LAYER: Raw ingestion from CSV files via Auto Loader
-- Target schema: cmegdemos_catalog.loyalty_bronze
-- =============================================================================

-- Raw Customer Events
CREATE OR REFRESH STREAMING TABLE cmegdemos_catalog.loyalty_bronze.raw_customer_events
AS SELECT
  *,
  _metadata.file_path AS source_file,
  _metadata.file_modification_time AS file_mod_time
FROM STREAM read_files(
  '/Volumes/cmegdemos_catalog/loyalty_bronze/raw_files/events/',
  format => 'csv',
  header => true,
  inferColumnTypes => false
);

-- Raw Support Tickets
CREATE OR REFRESH STREAMING TABLE cmegdemos_catalog.loyalty_bronze.raw_support_tickets
AS SELECT
  *,
  _metadata.file_path AS source_file,
  _metadata.file_modification_time AS file_mod_time
FROM STREAM read_files(
  '/Volumes/cmegdemos_catalog/loyalty_bronze/raw_files/tickets/',
  format => 'csv',
  header => true,
  inferColumnTypes => false
);

-- Raw Billing Transactions
CREATE OR REFRESH STREAMING TABLE cmegdemos_catalog.loyalty_bronze.raw_billing_transactions
AS SELECT
  *,
  _metadata.file_path AS source_file,
  _metadata.file_modification_time AS file_mod_time
FROM STREAM read_files(
  '/Volumes/cmegdemos_catalog/loyalty_bronze/raw_files/billing/',
  format => 'csv',
  header => true,
  inferColumnTypes => false
);
