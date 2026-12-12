COPY (
  SELECT
    msno,
    city,
    CASE WHEN bd BETWEEN 10 AND 90 THEN bd END AS age,
    COALESCE(gender, 'unknown') AS gender,
    registered_via,
    try_strptime(CAST(registration_init_time AS VARCHAR), '%Y%m%d')::DATE AS reg_date
  FROM '${PARQUET}/members_v3.parquet'
) TO '${SILVER}/members_clean.parquet' (FORMAT PARQUET, COMPRESSION ZSTD);