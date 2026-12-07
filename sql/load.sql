\set ON_ERROR_STOP on
BEGIN;
TRUNCATE cars;
\copy cars (name,brand,fuel,seller_type,transmission,owner,year,km_driven,engine_cc,power_bhp,seats,price_inr,group_id) FROM 'data/processed/cars.csv' WITH (FORMAT CSV, HEADER true)
COMMIT;
