DROP TABLE IF EXISTS users;
CREATE TABLE users (
  id INTEGER PRIMARY KEY,
  name TEXT,
  age INTEGER
);
INSERT INTO users (name, age) VALUES
  ('alice', 30),
  ('bob', 20),
  ('carol', 25);

