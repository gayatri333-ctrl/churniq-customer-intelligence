COPY (
  WITH base AS (
    SELECT msno, spell_start, duration,
           strftime(spell_start, '%Y-%m') AS cohort_month,
           CASE WHEN is_auto_renew = 1 THEN 'auto-renew' ELSE 'manual' END AS renewal_type
    FROM '${GOLD}/survival_table.parquet'
    WHERE is_new_subscriber
  ),
  months AS (
    SELECT CAST(k AS INTEGER) AS k FROM range(1, 13) t(k)
  )
  SELECT b.cohort_month, b.renewal_type, m.k AS months_since_start,
         COUNT(*) AS users_observable,
         SUM((b.duration > 30 * m.k)::INT) AS users_retained
  FROM base b CROSS JOIN months m
  WHERE b.spell_start + CAST(30 * m.k + 30 AS INTEGER) <= DATE '2017-03-31'
  GROUP BY 1, 2, 3
) TO '${GOLD}/cohort_retention.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);