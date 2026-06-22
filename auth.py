# auth.py

import sqlite3
from db import get_db_connection
from passlib.context import CryptContext

pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")


def hash_password(password):
    return pwd_context.hash(password)


def verify_password(password, hashed):
    return pwd_context.verify(password, hashed)


# ---------------- PATIENT REGISTER ----------------
def register_patient(name, email, password):

    conn = get_db_connection()
    cur = conn.cursor()

    try:
        cur.execute(
            """
            INSERT INTO users (name,email,password,role)
            VALUES (?,?,?,?)
            """,
            (name,email,hash_password(password),"patient")
        )

        conn.commit()
        return True

    except sqlite3.IntegrityError:
        return False

    finally:
        conn.close()


# ---------------- LOGIN (Doctor + Patient) ----------------

def login_user(email,password):

    conn = get_db_connection()
    cur = conn.cursor()

    cur.execute(
        "SELECT user_id,password,role FROM users WHERE email=?",
        (email,)
    )

    user = cur.fetchone()
    conn.close()

    if user is None:
        return None

    if verify_password(password,user["password"]):

        return {
            "user_id": user["user_id"],
            "role": user["role"]
        }

    return None

# # ---------------- SAVE RESULT ----------------
# def save_result(user_id: int, patient_id: str, csv_filename: str, predicted_class: str, probability: float):
#     conn = get_db_connection()
#     cur = conn.cursor()

#     cur.execute("""
#         INSERT INTO results (user_id, patient_id, csv_filename, predicted_class, probability)
#         VALUES (?, ?, ?, ?, ?)
#     """, (user_id, patient_id, csv_filename, predicted_class, probability))

#     conn.commit()
#     conn.close()

    