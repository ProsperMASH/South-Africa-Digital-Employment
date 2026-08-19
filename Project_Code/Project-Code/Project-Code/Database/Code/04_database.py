import os
import pandas as pd
import mysql.connector
from mysql.connector import Error as MySQLError

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "Data")

DB_CONFIG = {
    "host": "localhost",
    "user": "root",
    "password": "root",
}
DB_NAME = "sa_digital_labour"


def get_server_connection():
    """Connect to the MySQL server (no database selected yet)."""
    return mysql.connector.connect(**DB_CONFIG)


def get_db_connection():
    """Connect directly to the project database."""
    return mysql.connector.connect(database=DB_NAME, **DB_CONFIG)


# ---------------------------------------------------------------------------
# 0. CREATE DATABASE (fresh each run, so the script is idempotent/re-runnable)
# ---------------------------------------------------------------------------
def create_database():
    try:
        conn = get_server_connection()
        cur = conn.cursor()
        cur.execute(f"DROP DATABASE IF EXISTS {DB_NAME}")
        cur.execute(f"CREATE DATABASE {DB_NAME} CHARACTER SET utf8mb4")
        conn.commit()
        print(f"Database '{DB_NAME}' created")
    except MySQLError as e:
        print(f"[ERROR] create_database failed: {e}")
        raise
    finally:
        cur.close()
        conn.close()


# ---------------------------------------------------------------------------
# 1. CREATE SCHEMA
# ---------------------------------------------------------------------------
def create_schema(conn):
    try:
        cur = conn.cursor()
        cur.execute("""
        CREATE TABLE IF NOT EXISTS unemployment (
            id                INT AUTO_INCREMENT PRIMARY KEY,
            country_code      VARCHAR(3)   NOT NULL,
            country           VARCHAR(100) NOT NULL,
            year              INT          NOT NULL,
            unemployment_rate DECIMAL(6,3) NOT NULL,
            is_forecast       TINYINT(1)   NOT NULL DEFAULT 0,
            UNIQUE KEY uq_unemployment_country_year (country_code, year)
        ) ENGINE=InnoDB
        """)
        cur.execute("""
        CREATE TABLE IF NOT EXISTS internet_use (
            id                INT AUTO_INCREMENT PRIMARY KEY,
            country_code      VARCHAR(3)   NOT NULL,
            country           VARCHAR(100) NOT NULL,
            year              INT          NOT NULL,
            internet_use_pct  DECIMAL(6,3) NOT NULL,
            UNIQUE KEY uq_internet_country_year (country_code, year)
        ) ENGINE=InnoDB
        """)
        cur.execute("CREATE INDEX idx_unemployment_country ON unemployment(country_code)")
        cur.execute("CREATE INDEX idx_internet_country ON internet_use(country_code)")
        cur.execute("CREATE INDEX idx_unemployment_year ON unemployment(year)")
        cur.execute("CREATE INDEX idx_internet_year ON internet_use(year)")
        conn.commit()
        print("Schema created: unemployment, internet_use (+ 4 indexes)")
    except MySQLError as e:
        conn.rollback()
        print(f"[ERROR] create_schema failed: {e}")
        raise
    finally:
        cur.close()


# ---------------------------------------------------------------------------
# 2. LOAD DATA (bulk insert from cleaned CSVs)
# ---------------------------------------------------------------------------
def load_data(conn):
    try:
        cur = conn.cursor()
        unemployment = pd.read_csv(f"{DATA_DIR}/unemployment_sa.csv")
        internet = pd.read_csv(f"{DATA_DIR}/internet_use_sa.csv")

        unemployment_rows = list(unemployment[
            ["country_code", "country", "year", "unemployment_rate", "is_forecast"]
        ].itertuples(index=False, name=None))
        cur.executemany(
            "INSERT IGNORE INTO unemployment "
            "(country_code, country, year, unemployment_rate, is_forecast) "
            "VALUES (%s, %s, %s, %s, %s)", unemployment_rows
        )

        internet_rows = list(internet[
            ["country_code", "country", "year", "internet_use_pct"]
        ].itertuples(index=False, name=None))
        cur.executemany(
            "INSERT IGNORE INTO internet_use "
            "(country_code, country, year, internet_use_pct) "
            "VALUES (%s, %s, %s, %s)", internet_rows
        )
        conn.commit()

        cur.execute("SELECT COUNT(*) FROM unemployment")
        n_unemp = cur.fetchone()[0]
        cur.execute("SELECT COUNT(*) FROM internet_use")
        n_net = cur.fetchone()[0]
        print(f"Loaded {n_unemp:,} rows into 'unemployment', {n_net:,} rows into 'internet_use'")
    except (MySQLError, KeyError, ValueError) as e:
        conn.rollback()
        print(f"[ERROR] load_data failed: {e}")
        raise
    finally:
        cur.close()


# ---------------------------------------------------------------------------
# 3. QUERIES
# ---------------------------------------------------------------------------
def run_queries(conn):
    print("\n" + "=" * 70)
    print("QUERY 1: South Africa - every year both datasets have a figure")
    print("=" * 70)
    df = pd.read_sql("""
        SELECT u.year, u.unemployment_rate, iu.internet_use_pct
        FROM unemployment u
        JOIN internet_use iu ON u.country_code = iu.country_code AND u.year = iu.year
        WHERE u.country_code = %s
        ORDER BY u.year
    """, conn, params=("ZAF",))
    print(df.to_string(index=False))

    print("\n" + "=" * 70)
    print("QUERY 2: Top 5 countries by internet use in 2017, joined to their unemployment (JOIN)")
    print("=" * 70)
    df = pd.read_sql("""
        SELECT iu.country, iu.internet_use_pct, u.unemployment_rate
        FROM internet_use iu
        JOIN unemployment u ON iu.country_code = u.country_code AND iu.year = u.year
        WHERE iu.year = 2017
        ORDER BY iu.internet_use_pct DESC
        LIMIT 5
    """, conn)
    print(df.to_string(index=False))

    print("\n" + "=" * 70)
    print("QUERY 3: Countries with 2017 unemployment above the 2017 cross-country average (subquery)")
    print("=" * 70)
    df = pd.read_sql("""
        SELECT u.country, u.unemployment_rate, iu.internet_use_pct
        FROM unemployment u
        JOIN internet_use iu ON u.country_code = iu.country_code AND u.year = iu.year
        WHERE u.year = 2017
          AND u.unemployment_rate > (
              SELECT AVG(unemployment_rate) FROM unemployment WHERE year = 2017
          )
        ORDER BY u.unemployment_rate DESC
        LIMIT 10
    """, conn)
    print(df.to_string(index=False))

    print("\n" + "=" * 70)
    print("QUERY 4: South Africa's full internet-use trend, 2007-2017 (aggregate-free SELECT)")
    print("=" * 70)
    df = pd.read_sql("""
        SELECT year, internet_use_pct
        FROM internet_use
        WHERE country_code = 'ZAF'
        ORDER BY year
    """, conn)
    print(df.to_string(index=False))

    return df


# ---------------------------------------------------------------------------
# 4. SAFE UPDATE / DELETE DEMONSTRATION
# ---------------------------------------------------------------------------
def demonstrate_update_delete(conn):
    print("\n" + "=" * 70)
    print("UPDATE / DELETE DEMONSTRATION (parameterised + transactional)")
    print("=" * 70)
    try:
        cur = conn.cursor()

        # --- Safe UPDATE: apply a hypothetical data revision (+0.5pp) to South
        #     Africa's 2017 internet-use figure. Parameterised query = no SQL
        #     injection risk, and the change is verified before being reverted.
        cur.execute(
            "SELECT internet_use_pct FROM internet_use WHERE country_code=%s AND year=%s",
            ("ZAF", 2017)
        )
        before = float(cur.fetchone()[0])
        revised_value = round(before + 0.5, 2)
        cur.execute(
            "UPDATE internet_use SET internet_use_pct = %s WHERE country_code = %s AND year = %s",
            (revised_value, "ZAF", 2017)
        )
        conn.commit()
        cur.execute(
            "SELECT internet_use_pct FROM internet_use WHERE country_code=%s AND year=%s",
            ("ZAF", 2017)
        )
        after = float(cur.fetchone()[0])
        print(f"UPDATE ok: ZAF 2017 internet_use_pct {before} -> {after} "
              f"(simulated data revision, parameterised query)")

        # Revert so the database stays consistent with the source CSV / report figures
        cur.execute(
            "UPDATE internet_use SET internet_use_pct = %s WHERE country_code = %s AND year = %s",
            (before, "ZAF", 2017)
        )
        conn.commit()
        cur.execute(
            "SELECT internet_use_pct FROM internet_use WHERE country_code=%s AND year=%s",
            ("ZAF", 2017)
        )
        reverted = float(cur.fetchone()[0])
        print(f"Reverted for consistency: ZAF 2017 internet_use_pct -> {reverted}")

        # --- Safe DELETE: insert a temporary test row, confirm it exists, then remove it ---
        cur.execute(
            "INSERT INTO internet_use (country_code, country, year, internet_use_pct) "
            "VALUES (%s, %s, %s, %s)", ("TST", "Test Country", 2099, 99.9)
        )
        conn.commit()
        cur.execute("SELECT COUNT(*) FROM internet_use WHERE country_code=%s", ("TST",))
        n_before = cur.fetchone()[0]
        print(f"Inserted temporary test row (count now: {n_before})")

        cur.execute("DELETE FROM internet_use WHERE country_code = %s", ("TST",))
        conn.commit()
        cur.execute("SELECT COUNT(*) FROM internet_use WHERE country_code=%s", ("TST",))
        n_after = cur.fetchone()[0]
        print(f"DELETE ok: temporary test row removed (count now: {n_after})")

    except MySQLError as e:
        conn.rollback()
        print(f"[ERROR] update/delete failed, transaction rolled back: {e}")
        raise
    finally:
        cur.close()


# ---------------------------------------------------------------------------
# 5. RELOAD INTO PANDAS + EXPORT
# ---------------------------------------------------------------------------
def export_from_db(conn):
    df = pd.read_sql("""
        SELECT u.country, u.year, u.unemployment_rate, iu.internet_use_pct
        FROM unemployment u
        JOIN internet_use iu ON u.country_code = iu.country_code AND u.year = iu.year
        WHERE u.year = 2017
        ORDER BY u.unemployment_rate DESC
    """, conn)
    df.to_csv(f"{DATA_DIR}/db_export_joined.csv", index=False)
    print(f"\nExported joined query result ({len(df)} rows) -> data/db_export_joined.csv")
    return df


if __name__ == "__main__":
    create_database()
    conn = get_db_connection()
    try:
        create_schema(conn)
        load_data(conn)
        run_queries(conn)
        demonstrate_update_delete(conn)
        export_from_db(conn)
        print(f"\nDatabase ready: mysql://root:root@localhost/{DB_NAME}")
    finally:
        conn.close()
