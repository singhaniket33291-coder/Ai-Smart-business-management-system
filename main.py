"""
AI Smart Business Management System (MVP)
Modules: Products/Inventory, Billing, Low-stock alerts, Profit report,
         ML-based sales forecasting.
Stack: Python, SQLite (SQL), Pandas, Scikit-learn
"""
import random
import sqlite3
from datetime import date, timedelta

import pandas as pd
from sklearn.linear_model import LinearRegression

DB = "business.db"


def get_conn():
    return sqlite3.connect(DB)


def init_db():
    with get_conn() as c:
        c.executescript("""
        CREATE TABLE IF NOT EXISTS products(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT UNIQUE NOT NULL,
            cost REAL NOT NULL,
            price REAL NOT NULL,
            stock INTEGER NOT NULL,
            min_stock INTEGER NOT NULL DEFAULT 5
        );
        CREATE TABLE IF NOT EXISTS sales(
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            product_id INTEGER NOT NULL,
            qty INTEGER NOT NULL,
            total REAL NOT NULL,
            sale_date TEXT NOT NULL,
            FOREIGN KEY(product_id) REFERENCES products(id)
        );
        """)


# ---------- Inventory ----------
def add_product(name, cost, price, stock, min_stock=5):
    with get_conn() as c:
        c.execute(
            "INSERT INTO products(name, cost, price, stock, min_stock) "
            "VALUES (?, ?, ?, ?, ?)",
            (name, cost, price, stock, min_stock),
        )
    print(f"Product '{name}' added.")


def show_inventory():
    with get_conn() as c:
        df = pd.read_sql_query(
            "SELECT id, name, cost, price, stock, min_stock FROM products", c
        )
    print(df.to_string(index=False) if not df.empty else "No products yet.")


def low_stock_alerts():
    with get_conn() as c:
        rows = c.execute(
            "SELECT name, stock, min_stock FROM products WHERE stock <= min_stock"
        ).fetchall()
    if not rows:
        print("All products are sufficiently stocked.")
    for name, stock, min_stock in rows:
        print(f"LOW STOCK: {name} (stock={stock}, minimum={min_stock})")


# ---------- Billing / Sales ----------
def make_sale(product_id, qty, sale_date=None):
    sale_date = sale_date or date.today().isoformat()
    with get_conn() as c:
        row = c.execute(
            "SELECT name, price, stock FROM products WHERE id = ?", (product_id,)
        ).fetchone()
        if row is None:
            print("Product not found.")
            return
        name, price, stock = row
        if qty > stock:
            print(f"Not enough stock. Available: {stock}")
            return
        total = price * qty
        c.execute(
            "INSERT INTO sales(product_id, qty, total, sale_date) VALUES (?, ?, ?, ?)",
            (product_id, qty, total, sale_date),
        )
        c.execute("UPDATE products SET stock = stock - ? WHERE id = ?", (qty, product_id))
    print("----- BILL -----")
    print(f"Date    : {sale_date}")
    print(f"Item    : {name}")
    print(f"Qty     : {qty} x {price}")
    print(f"Total   : {total}")
    print("----------------")


# ---------- Reports ----------
def profit_report():
    with get_conn() as c:
        df = pd.read_sql_query(
            """SELECT p.name, SUM(s.qty) AS units_sold, SUM(s.total) AS revenue,
                      SUM(s.total - s.qty * p.cost) AS profit
               FROM sales s JOIN products p ON p.id = s.product_id
               GROUP BY p.name ORDER BY profit DESC""",
            c,
        )
    if df.empty:
        print("No sales yet.")
        return
    print(df.to_string(index=False))
    print(f"\nTotal revenue: {df['revenue'].sum():.2f}")
    print(f"Total profit : {df['profit'].sum():.2f}")


# ---------- AI: Sales forecasting ----------
def forecast_sales(days=7):
    with get_conn() as c:
        df = pd.read_sql_query(
            "SELECT sale_date, SUM(total) AS revenue FROM sales GROUP BY sale_date", c
        )
    if len(df) < 5:
        print("Need at least 5 days of sales data to forecast. Try demo data (option 8).")
        return
    df["sale_date"] = pd.to_datetime(df["sale_date"])
    df = df.set_index("sale_date").asfreq("D", fill_value=0)
    X = [[i] for i in range(len(df))]
    model = LinearRegression().fit(X, df["revenue"])
    future = [[len(df) + i] for i in range(days)]
    preds = model.predict(future)
    start = df.index[-1] + timedelta(days=1)
    print(f"Predicted sales for next {days} days:")
    for i, p in enumerate(preds):
        print(f"  {(start + timedelta(days=i)).date()} : {max(p, 0):.2f}")


# ---------- Demo data ----------
def load_demo_data():
    for args in [("Pen", 5, 10, 500, 20), ("Notebook", 30, 50, 300, 15), ("Bag", 300, 500, 150, 5)]:
        try:
            add_product(*args)
        except sqlite3.IntegrityError:
            pass
    random.seed(1)
    for d in range(30, 0, -1):
        day = (date.today() - timedelta(days=d)).isoformat()
        for pid in (1, 2, 3):
            make_sale_quiet(pid, random.randint(1, 3) + (30 - d) // 10, day)
    print("Demo data loaded (30 days of sales).")


def make_sale_quiet(product_id, qty, sale_date):
    with get_conn() as c:
        price, stock = c.execute(
            "SELECT price, stock FROM products WHERE id = ?", (product_id,)
        ).fetchone()
        qty = min(qty, stock)
        if qty <= 0:
            return
        c.execute(
            "INSERT INTO sales(product_id, qty, total, sale_date) VALUES (?, ?, ?, ?)",
            (product_id, qty, price * qty, sale_date),
        )
        c.execute("UPDATE products SET stock = stock - ? WHERE id = ?", (qty, product_id))


# ---------- Menu ----------
MENU = """
===== AI Smart Business Management System =====
1. Add product
2. Show inventory
3. Make sale (billing)
4. Low-stock alerts
5. Profit report
6. Forecast next 7 days sales (AI)
8. Load demo data
0. Exit
"""


def main():
    init_db()
    while True:
        print(MENU)
        choice = input("Choose: ").strip()
        try:
            if choice == "1":
                add_product(
                    input("Name: "),
                    float(input("Cost price: ")),
                    float(input("Selling price: ")),
                    int(input("Stock: ")),
                    int(input("Minimum stock alert level: ") or 5),
                )
            elif choice == "2":
                show_inventory()
            elif choice == "3":
                show_inventory()
                make_sale(int(input("Product id: ")), int(input("Quantity: ")))
            elif choice == "4":
                low_stock_alerts()
            elif choice == "5":
                profit_report()
            elif choice == "6":
                forecast_sales(7)
            elif choice == "8":
                load_demo_data()
            elif choice == "0":
                break
            else:
                print("Invalid choice.")
        except (ValueError, sqlite3.IntegrityError) as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    main()
