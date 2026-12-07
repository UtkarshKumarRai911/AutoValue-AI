-- 1. Median historical listing price and inventory mix, with minimum sample size.
SELECT brand, COUNT(*) AS listings,
       ROUND(PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY price_inr)::numeric, 0) AS median_price_inr
FROM cars GROUP BY brand HAVING COUNT(*) >= 20 ORDER BY listings DESC;

-- 2. Within-brand manufacturing-year comparisons (cross-sectional, not causal depreciation).
WITH annual AS (
 SELECT brand, year, COUNT(*) AS n,
        PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY price_inr) AS median_price
 FROM cars GROUP BY brand, year HAVING COUNT(*) >= 10
)
SELECT *, LAG(median_price) OVER (PARTITION BY brand ORDER BY year) AS prior_observed_year_median
FROM annual ORDER BY brand, year;

-- 3. Most expensive records within each brand; ties preserved.
WITH ranked AS (
 SELECT name, brand, year, price_inr,
        DENSE_RANK() OVER (PARTITION BY brand ORDER BY price_inr DESC) AS price_rank
 FROM cars
)
SELECT * FROM ranked WHERE price_rank <= 3 ORDER BY brand, price_rank;

-- 4. Mileage bands and price by fuel; descriptive only.
SELECT fuel, WIDTH_BUCKET(km_driven, 0, 200000, 4) AS mileage_band,
       COUNT(*) AS n, AVG(price_inr) AS mean_price
FROM cars GROUP BY fuel, mileage_band HAVING COUNT(*) >= 10 ORDER BY fuel, mileage_band;
