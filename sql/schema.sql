CREATE TABLE IF NOT EXISTS cars (
 name TEXT NOT NULL, brand TEXT NOT NULL, fuel TEXT, seller_type TEXT,
 transmission TEXT, owner TEXT, year INTEGER NOT NULL CHECK (year BETWEEN 1950 AND 2026),
 km_driven DOUBLE PRECISION NOT NULL CHECK (km_driven >= 0),
 engine_cc DOUBLE PRECISION, power_bhp DOUBLE PRECISION, seats DOUBLE PRECISION,
 price_inr DOUBLE PRECISION NOT NULL CHECK (price_inr > 0), group_id TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS cars_brand_year ON cars (brand, year);
CREATE INDEX IF NOT EXISTS cars_group_id ON cars (group_id);
