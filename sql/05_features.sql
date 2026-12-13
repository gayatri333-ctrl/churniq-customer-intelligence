WITH tx AS (
  SELECT * FROM '${SILVER}/transactions_clean.parquet'
  WHERE transaction_date <= DATE '${SNAP}'
),
latest AS (
  SELECT msno, payment_method_id, payment_plan_days, plan_list_price,
         actual_amount_paid, is_auto_renew, is_cancel,
         transaction_date AS last_tx_date,
         membership_expire_date AS expire_at_snap
  FROM tx
  QUALIFY ROW_NUMBER() OVER (
    PARTITION BY msno ORDER BY membership_expire_date DESC, transaction_date DESC
  ) = 1
),
agg AS (
  SELECT msno,
         MIN(transaction_date) AS first_tx_date,
         COUNT(*) AS n_tx,
         SUM(is_cancel) AS n_cancels,
         SUM((actual_amount_paid < plan_list_price)::INT) AS n_discounted,
         AVG(actual_amount_paid) AS avg_paid,
         SUM((transaction_date > DATE '${SNAP}' - 90)::INT) AS n_tx_last_90d
  FROM tx
  GROUP BY msno
),
due AS (
  SELECT l.msno, l.payment_method_id, l.payment_plan_days, l.plan_list_price,
         l.actual_amount_paid, l.is_auto_renew, l.is_cancel, l.last_tx_date,
         l.expire_at_snap, a.first_tx_date, a.n_tx, a.n_cancels,
         a.n_discounted, a.avg_paid, a.n_tx_last_90d
  FROM latest l
  JOIN agg a USING (msno)
  WHERE l.expire_at_snap > DATE '${SNAP}'
    AND l.expire_at_snap <= DATE '${SNAP}' + 90
),
renewed AS (
  SELECT DISTINCT d.msno
  FROM due d
  JOIN '${SILVER}/transactions_clean.parquet' f
    ON f.msno = d.msno
   AND f.transaction_date > DATE '${SNAP}'
   AND f.transaction_date <= d.expire_at_snap + 30
   AND f.membership_expire_date > d.expire_at_snap
)
SELECT
  DATE '${SNAP}' AS snapshot_date,
  d.msno,
  (d.expire_at_snap - DATE '${SNAP}') AS days_to_expire,
  d.payment_method_id,
  d.payment_plan_days,
  d.plan_list_price,
  d.actual_amount_paid,
  (d.plan_list_price - d.actual_amount_paid) AS discount,
  d.is_auto_renew,
  d.is_cancel AS last_is_cancel,
  (DATE '${SNAP}' - d.first_tx_date) AS tenure_days,
  (d.first_tx_date < DATE '2015-02-01') AS tenure_truncated,
  d.n_tx, d.n_cancels, d.n_discounted, d.avg_paid, d.n_tx_last_90d,
  (DATE '${SNAP}' - d.last_tx_date) AS days_since_last_tx,
  ((d.expire_at_snap - d.last_tx_date) - d.payment_plan_days) AS bonus_days,
  (d.last_tx_date = last_day(d.last_tx_date))::INT AS bought_on_month_end,
  m.city, m.age, m.gender, m.registered_via,
  CASE WHEN m.reg_date <= DATE '${SNAP}'
       THEN DATE '${SNAP}' - m.reg_date END AS days_since_registration,
  (m.reg_date IS NOT NULL) AS has_member_row,
  (r.msno IS NULL)::INT AS churn_90d
FROM due d
LEFT JOIN '${SILVER}/members_clean.parquet' m USING (msno)
LEFT JOIN renewed r USING (msno)