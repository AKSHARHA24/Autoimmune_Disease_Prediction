from auth import hash_password
from db import get_db_connection
import sqlite3

# Doctor data
doctors = [
    ("Dr. John", "john@hospital.com", "doc123"),
    ("Dr. Smith", "smith@hospital.com", "doc123"),
    ("Dr. Priya", "priya@hospital.com", "doc123"),
    ("Dr. Arjun", "arjun@hospital.com", "doc123"),
    ("Dr. Meera", "meera@hospital.com", "doc123")
]

conn = get_db_connection()
cur = conn.cursor()

for name, email, password in doctors:
    try:
        cur.execute(
            """
            INSERT INTO users (name,email,password,role)
            VALUES (?,?,?,?)
            """,
            (name, email, hash_password(password), "doctor")
        )
    except sqlite3.IntegrityError:
        print(f"{email} already exists")

conn.commit()
conn.close()

print("5 doctors inserted successfully")