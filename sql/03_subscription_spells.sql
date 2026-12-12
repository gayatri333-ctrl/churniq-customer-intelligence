COPY (
  WITH tx AS (
    SELECT msno, transaction_date, membership_expire_date
    FROM '${SILVER}/transactions_clean.parquet'
    WHERE msno NOT IN (
      SELECT DISTINCT msno FROM '${SILVER}/transactions_clean.parquet'
      WHERE days_to_expire > 1000
    )
  ),
  ordered AS (
    SELECT *,
      MAX(membership_expire_date) OVER (
        PARTITION BY msno
        ORDER BY transaction_date, membership_expire_date
        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
      ) AS prev_max_expire
    FROM tx
  ),
  flagged AS (
    SELECT *,
      CASE WHEN prev_max_expire IS NULL
             OR transaction_date > prev_max_expire + 30
           THEN 1 ELSE 0 END AS new_spell
    FROM ordered
  ),
  numbered AS (
    SELECT *,
      SUM(new_spell) OVER (
        PARTITION BY msno
        ORDER BY transaction_date, membership_expire_date
        ROWS UNBOUNDED PRECEDING
      ) AS spell_id
    FROM flagged
  ),
  spells AS (
    SELECT msno, spell_id,
           MIN(transaction_date) AS spell_start,
           MAX(membership_expire_date) AS spell_end,
           COUNT(*) AS n_transactions
    FROM numbered
    GROUP BY msno, spell_id
  ),
  with_next AS (
    SELECT *,
      LEAD(spell_start) OVER (PARTITION BY msno ORDER BY spell_id) AS next_spell_start
    FROM spells
  )
  SELECT
    msno, spell_id, spell_start, spell_end, n_transactions,
    (next_spell_start IS NOT NULL
       OR spell_end + 30 <= DATE '2017-03-31') AS is_churned,
    CASE WHEN next_spell_start IS NOT NULL
              OR spell_end + 30 <= DATE '2017-03-31'
         THEN spell_end - spell_start
         ELSE LEAST(spell_end, DATE '2017-03-31') - spell_start
    END AS duration_days
  FROM with_next
) TO '${SILVER}/subscription_spells.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);