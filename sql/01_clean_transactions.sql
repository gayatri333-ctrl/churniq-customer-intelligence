COPY (
  WITH combined AS (
    SELECT * FROM '${PARQUET}/transactions.parquet'
    UNION ALL BY NAME
    SELECT * FROM '${PARQUET}/transactions_v2.parquet'
  ),
  dated AS (
    SELECT
      msno,
      payment_method_id,
      payment_plan_days,
      plan_list_price,
      actual_amount_paid,
      is_auto_renew,
      is_cancel,
      try_strptime(CAST(transaction_date AS VARCHAR), '%Y%m%d')::DATE AS transaction_date,
      try_strptime(CAST(membership_expire_date AS VARCHAR), '%Y%m%d')::DATE AS membership_expire_date
    FROM combined
    WHERE msno IS NOT NULL
  ),
  valid AS (
    SELECT
      *,
      (membership_expire_date - transaction_date) AS days_to_expire,
      (payment_plan_days <= 0) AS flag_zero_plan_days,
      (actual_amount_paid = 0) AS flag_zero_paid
    FROM dated
    WHERE transaction_date IS NOT NULL
      AND membership_expire_date IS NOT NULL
      AND membership_expire_date >= transaction_date
  )
  SELECT * FROM valid
  QUALIFY ROW_NUMBER() OVER (
    PARTITION BY msno, transaction_date, membership_expire_date
    ORDER BY actual_amount_paid DESC, is_cancel DESC
  ) = 1
) TO '${SILVER}/transactions_clean.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);