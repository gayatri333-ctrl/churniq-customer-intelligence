COPY (
  WITH first_spell AS (
    SELECT * FROM '${SILVER}/subscription_spells.parquet' WHERE spell_id = 1
  ),
  first_tx AS (
    SELECT t.msno, t.payment_method_id, t.payment_plan_days, t.plan_list_price,
           t.actual_amount_paid, t.is_auto_renew, t.flag_zero_paid
    FROM '${SILVER}/transactions_clean.parquet' t
    JOIN first_spell s ON t.msno = s.msno AND t.transaction_date = s.spell_start
    QUALIFY ROW_NUMBER() OVER (
      PARTITION BY t.msno ORDER BY t.membership_expire_date DESC
    ) = 1
  )
  SELECT
    s.msno,
    GREATEST(s.duration_days, 1) AS duration,
    s.is_churned::INT AS event,
    s.spell_start,
    (s.spell_start >= DATE '2015-02-01') AS is_new_subscriber,
    f.payment_method_id,
    f.payment_plan_days,
    f.plan_list_price,
    f.actual_amount_paid,
    (f.plan_list_price - f.actual_amount_paid) AS discount,
    f.is_auto_renew,
    f.flag_zero_paid,
    m.city, m.age, m.gender, m.registered_via, m.reg_date,
    CASE WHEN m.reg_date IS NOT NULL AND m.reg_date <= s.spell_start
         THEN s.spell_start - m.reg_date END AS days_registered_before_start,
    (m.reg_date IS NOT NULL) AS has_member_row
  FROM first_spell s
  LEFT JOIN first_tx f USING (msno)
  LEFT JOIN '${SILVER}/members_clean.parquet' m USING (msno)
) TO '${GOLD}/survival_table.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);