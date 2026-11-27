-- Example SQL queries on transplants.db (built by etl.py)
-- Run with: sqlite3 transplants.db < queries.sql

.headers on
.mode column

-- 1. Transplants, wait-list and deaths on the wait-list by province, 2022
SELECT
    region,
    SUM(CASE WHEN "table" = 'transplants'    AND category = 'Total'  THEN count END) AS transplants,
    SUM(CASE WHEN "table" = 'waitlist'       AND category = 'Total'  THEN count END) AS waiting,
    SUM(CASE WHEN "table" = 'waitlist_exits' AND category = 'Deaths' THEN count END) AS deaths_waiting
FROM counts
WHERE organ_group = 'Overall total'
GROUP BY region
ORDER BY waiting DESC;

-- 2. Kidney wait-list vs kidney transplants (adults), where most demand sits
SELECT
    region,
    SUM(CASE WHEN "table" = 'waitlist'    AND category = 'Total' THEN count END) AS adults_waiting_kidney,
    SUM(CASE WHEN "table" = 'transplants' AND category = 'Total' THEN count END) AS adult_kidney_transplants
FROM counts
WHERE organ_group = 'Kidney single adult'
GROUP BY region
ORDER BY adults_waiting_kidney DESC;

-- 3. Living donor share of transplants by province
SELECT
    region,
    ROUND(1.0 * SUM(CASE WHEN category IN ('LR', 'LUR') THEN count END)
              / SUM(CASE WHEN category = 'Total' THEN count END), 3) AS living_donor_share
FROM counts
WHERE "table" = 'transplants' AND organ_group = 'Overall total'
GROUP BY region
ORDER BY living_donor_share DESC;

-- 4. Change in deceased donors, 2018 to 2022
SELECT
    region,
    SUM(CASE WHEN year = 2018 THEN donors END) AS donors_2018,
    SUM(CASE WHEN year = 2022 THEN donors END) AS donors_2022,
    SUM(CASE WHEN year = 2022 THEN donors END) - SUM(CASE WHEN year = 2018 THEN donors END) AS change
FROM donor_trend
GROUP BY region
ORDER BY change;

-- 5. National transplants by decade (historical table, from etl_historical.py)
SELECT
    (year / 10) * 10 AS decade,
    ROUND(AVG(total), 0) AS avg_transplants_per_year
FROM (
    SELECT year, SUM(transplants) AS total
    FROM historical_transplants
    WHERE organ = 'Total' AND donor_type = 'Total'
    GROUP BY year
)
GROUP BY decade
ORDER BY decade;
