from fastapi import FastAPI, Request, UploadFile, File,Depends,APIRouter
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import pandas as pd
import numpy as np
import pickle
import os
import shap
from collections import Counter
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.layers import Layer
import tensorflow.keras.backend as K
from fastapi import Form
from fastapi.responses import RedirectResponse
from passlib.context import CryptContext
from db import get_db_connection
from starlette.middleware.sessions import SessionMiddleware
from datetime import datetime
from fire import db
import matplotlib.pyplot as plt
from fastapi.staticfiles import StaticFiles
from datetime import datetime




app = FastAPI()
app.add_middleware(
    SessionMiddleware,
    secret_key="super-secret-key-change-this"
)

templates = Jinja2Templates(directory="templates")

port = int(os.environ.get("PORT", 10000))
pwd_context = CryptContext(schemes=["bcrypt"], deprecated="auto")
UPLOAD_DIR = "uploads"  # folder to save uploaded files
os.makedirs(UPLOAD_DIR, exist_ok=True)
app.mount("/uploads", StaticFiles(directory="uploads"), name="uploads")

def hash_password(password: str):
    return pwd_context.hash(password)

def verify_password(password: str, hashed: str):
    return pwd_context.verify(password, hashed)

# ---------------- REGISTER ----------------

@app.get("/register", response_class=HTMLResponse)
async def register_page(request: Request):
    return templates.TemplateResponse(
        "register.html",
        {"request": request, "msg": None}
    )


@app.post("/register")
async def register_user(
    request: Request,
    name: str = Form(...),
    email: str = Form(...),
    password: str = Form(...)
):
    conn = get_db_connection()
    cur = conn.cursor()

    try:
        cur.execute(
            """
            INSERT INTO users (name, email, password, role)
            VALUES (?, ?, ?, ?)
            """,
            (name, email, hash_password(password), "patient")
        )

        conn.commit()

        return RedirectResponse("/login", status_code=302)

    except Exception:
        return templates.TemplateResponse(
            "register.html",
            {
                "request": request,
                "msg": "Email already exists"
            }
        )

    finally:
        conn.close()


# ---------------- LOGIN PAGE ----------------

@app.get("/login", response_class=HTMLResponse)
async def login_page(request: Request):

    role = request.query_params.get("role")

    return templates.TemplateResponse(
        "login.html",
        {
            "request": request,
            "msg": None,
            "role": role
        }
    )


# ---------------- LOGIN SUBMIT ----------------

@app.post("/login")
async def login_user(
    request: Request,
    email: str = Form(...),
    password: str = Form(...)
):
    conn = get_db_connection()
    cur = conn.cursor()

    cur.execute(
        "SELECT user_id, password, role FROM users WHERE email = ?",
        (email,)
    )

    user = cur.fetchone()
    conn.close()

    if not user or not verify_password(password, user["password"]):
        return templates.TemplateResponse(
            "login.html",
            {
                "request": request,
                "msg": "Invalid email or password"
            }
        )

    # Redirect based on role
    if user["role"] == "doctor":
        response = RedirectResponse("/", status_code=302)
    else:
        response = RedirectResponse("/", status_code=302)

    # Save login session
    response.set_cookie(
        key="user_id",
        value=str(user["user_id"]),
        httponly=True,
        samesite="lax",
        max_age=60 * 60 * 24 * 30
    )

    return response


# ---------------- LOGOUT ----------------

@app.get("/logout")
async def logout():

    response = RedirectResponse("/", status_code=302)
    response.delete_cookie("user_id")

    return response

UPLOAD_DIR = "uploads"
MODEL_DIR = "models"

os.makedirs(UPLOAD_DIR, exist_ok=True)

LABELS = ["Healthy", "T1D", "MS"]
MAX_LEN = 26

model = None
cdr3_tokenizer = None
vgene_tokenizer = None
jgene_tokenizer = None

# ===============================
# 3. Custom Attention Layer
# ===============================
class AttentionLayer(Layer):
    def __init__(self, **kwargs):
        super(AttentionLayer, self).__init__(**kwargs)

    def build(self, input_shape):
        self.W = self.add_weight(name="att_weight", shape=(input_shape[-1], 1), initializer="normal")
        self.b = self.add_weight(name="att_bias", shape=(input_shape[1], 1), initializer="zeros")
        super(AttentionLayer, self).build(input_shape)

    def call(self, x):
        e = K.tanh(K.dot(x, self.W) + self.b)
        a = K.softmax(e, axis=1)
        output = x * a
        output = K.sum(output, axis=1)
        return output

# ===============================
# 4. Load Model & Tokenizers
# ===============================
def load_artifacts():
    global model, cdr3_tokenizer, vgene_tokenizer, jgene_tokenizer
    try:
        print("🔄 Loading model...")
        model = load_model(
            os.path.join(MODEL_DIR, "hybrid_cnn_bilstm_tcr_model.h5"),
            custom_objects={"AttentionLayer": AttentionLayer}
        )

        print("🔄 Loading tokenizers...")
        with open(os.path.join(MODEL_DIR, "cdr3_tokenizer.pkl"), "rb") as f:
            cdr3_tokenizer = pickle.load(f)

        with open(os.path.join(MODEL_DIR, "vgene_tokenizer.pkl"), "rb") as f:
            vgene_tokenizer = pickle.load(f)

        with open(os.path.join(MODEL_DIR, "jgene_tokenizer.pkl"), "rb") as f:
            jgene_tokenizer = pickle.load(f)

        print("✅ Model & tokenizers loaded successfully!")

    except Exception as e:
        print("❌ Error loading model:", e)

load_artifacts()

# ===============================
# 5. Prediction Function
# ===============================
def run_prediction(file_path: str, compute_shap=False):
    df = pd.read_csv(file_path)

    # Check columns
    for col in ["CDR3_seq", "V_gene", "J_gene"]:
        if col not in df.columns:
            raise ValueError(f"CSV must have a '{col}' column")

    # Extract
    cdr3_sequences = df["CDR3_seq"].astype(str).tolist()
    vgene_sequences = df["V_gene"].astype(str).tolist()
    jgene_sequences = df["J_gene"].astype(str).tolist()

    # Tokenize
    cdr3_encoded = cdr3_tokenizer.texts_to_sequences(cdr3_sequences)
    vgene_encoded = vgene_tokenizer.texts_to_sequences(vgene_sequences)
    jgene_encoded = jgene_tokenizer.texts_to_sequences(jgene_sequences)

    # Pad
    cdr3_padded = pad_sequences(cdr3_encoded, maxlen=MAX_LEN, padding="post")
    vgene_padded = pad_sequences(vgene_encoded, maxlen=MAX_LEN, padding="post")
    jgene_padded = pad_sequences(jgene_encoded, maxlen=MAX_LEN, padding="post")

    # Fix embedding crash
    cdr3_padded = np.clip(cdr3_padded, 0, 85)
    vgene_padded = np.clip(vgene_padded, 0, 85)
    jgene_padded = np.clip(jgene_padded, 0, 85)

    # ===============================
    # 🔥 Prediction FIRST
    # ===============================
    preds = model.predict([cdr3_padded, vgene_padded, jgene_padded])
    predictions = [LABELS[np.argmax(p)] for p in preds]

    result = {
        "final_diagnosis": predictions[0]
    }

    # ===============================
    # 🔥 SHAP AFTER prediction
    # ===============================
    if True:
        try:
            print("🧠 Running SHAP...")

            # Combine inputs
            X_combined = np.concatenate(
                [cdr3_padded, vgene_padded, jgene_padded],
                axis=1
            )

            # ✅ Correct slicing function
            def model_predict(data):
                seq = data[:, :26]
                v   = data[:, 26:52]
                j   = data[:, 52:78]
                return model.predict([seq, v, j])

            background = X_combined[:20]
            sample = X_combined[:10]

            explainer = shap.KernelExplainer(model_predict, background)
            shap_values = explainer.shap_values(sample)

            shap_path = os.path.join(
                UPLOAD_DIR,
                f"shap_{datetime.now().timestamp()}.png"
            )
            print("SHAP path:", shap_path)
            print("SHAP path:", shap_path)
            plt.figure()
            shap.summary_plot(shap_values, sample, show=False)
            plt.savefig(shap_path)
            plt.close()

            result["shap_plot"] = shap_path

            print("✅ SHAP done")

        except Exception as e:
            print("❌ SHAP error:", e)
            result["shap_error"] = str(e)

    return result


# ===============================
# DASHBOARD ROUTE
# ===============================
@app.post("/dashboard", response_class=HTMLResponse)
async def dashboard_upload(
    request: Request,
    file: UploadFile = File(...),
    patient_id: str = Form(...),
    shap_enable: bool = Form(False)
):
    file_path = os.path.join(UPLOAD_DIR, file.filename)

    with open(file_path, "wb") as f:
        f.write(await file.read())

    try:
        result = run_prediction(file_path, compute_shap=shap_enable)

        # 🔥 SAVE TO FIREBASE
        save_to_firestore(patient_id, result, file.filename)

        return templates.TemplateResponse(
            "dashboard.html",
            {"request": request, "result": result, "error": None}
        )

    except Exception as e:
        return templates.TemplateResponse(
            "dashboard.html",
            {"request": request, "result": None, "error": str(e)}
        )


def save_to_firestore(patient_id, result, filename):
    try:
        db.collection("patient_results").add({
            "patientId": patient_id,
            "filename": filename,
            "final_diagnosis": result.get("final_diagnosis", "Unknown"),
            "timestamp": datetime.utcnow()
        })
        print("✅ Saved to Firestore")

    except Exception as e:
        print("❌ Firestore Error:", e)

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):

    user_id = request.cookies.get("user_id")
    role = None

    if user_id:
        conn = get_db_connection()
        cur = conn.cursor()

        cur.execute(
            "SELECT role FROM users WHERE user_id = ?",
            (user_id,)
        )

        user = cur.fetchone()

        if user:
            role = user["role"]

        conn.close()

    return templates.TemplateResponse(
        "home.html",
        {
            "request": request,
            "role": role
        }
    )



@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard_page(request: Request):
    user_id = request.cookies.get("user_id")
    if not user_id:
        return RedirectResponse("/login", status_code=302)

    
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT predicted_class, probability 
        FROM results 
        WHERE user_id = ? 
        ORDER BY rowid DESC
    """, (user_id,))
    history = cur.fetchall()
    conn.close()

    return templates.TemplateResponse(
        "dashboard.html",
        {
            "request": request,
            "result": None,      
            "history": history,
            "error": None
        }
    )


@app.get("/history", response_class=HTMLResponse)
async def history_page(request: Request, patient_id: str = "", patient_name: str = ""):
    results = []

    patients_ref = db.collection("patients").stream()

    for doc in patients_ref:
        patient = doc.to_dict()
        pid = patient.get("patientId", "")
        name = patient.get("name", "")

        # Filters
        if patient_id and patient_id.lower() not in pid.lower():
            continue
        if patient_name and patient_name.lower() not in name.lower():
            continue

        # Fetch test results
        results_ref = db.collection("patient_results").where("patientId", "==", pid).stream()

        found = False
        for rdoc in results_ref:
            found = True
            r = rdoc.to_dict()

            # Format timestamp
            ts = r.get("timestamp")
            if ts:
                ts = ts.strftime("%Y-%m-%d") if hasattr(ts, "strftime") else str(ts)

            # ✅ Fetch final_diagnosis (check both top-level and nested)
            final_diag = r.get("final_diagnosis") or r.get("prediction_result", {}).get("final_diagnosis", "Pending")

            results.append({
                "timestamp": ts,
                "patient_id": pid,
                "patient_name": name,
                "filename": r.get("filename", "N/A"),
                "diagnosis": final_diag
            })

        # If patient exists but no test results yet
        if not found:
            results.append({
                "timestamp": None,
                "patient_id": pid,
                "patient_name": name,
                "filename": "—",
                "diagnosis": "No Tests Yet"
            })

    return templates.TemplateResponse("past.html", {"request": request, "results": results})

    


@app.get("/autoimmune", response_class=HTMLResponse)
async def autoimmune(request: Request):
    return templates.TemplateResponse("autoimmune.html", {"request": request})


@app.get("/project", response_class=HTMLResponse)
async def project(request: Request):
    return templates.TemplateResponse("project.html", {"request": request})

# Helper to get current user from cookie
def get_current_user(request: Request):
    user_id = request.cookies.get("user_id")
    if not user_id:
        raise HTTPException(status_code=303, detail="Not authenticated", headers={"Location": "/login"})
    
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT user_id, role FROM users WHERE user_id = ?", (user_id,))
    user = cur.fetchone()
    conn.close()
    
    if not user:
        raise HTTPException(status_code=303, detail="User not found", headers={"Location": "/login"})
    
    return user
@app.get("/appointments", response_class=HTMLResponse)
async def patient_appointments(request: Request, current_user: dict = Depends(get_current_user)):
    # Only patients should access this page
    if current_user["role"] != "patient":
        return RedirectResponse("/doctor-dashboard", status_code=302)
    
    return templates.TemplateResponse(
        "appointments.html",
        {
            "request": request,
            "user": current_user
        }
    )






def get_current_doctor(request: Request):
    """
    Dependency: Check if user is logged in and is a doctor.
    Returns user dict if valid, otherwise returns RedirectResponse.
    """
    user_id = request.cookies.get("user_id")

    # No login cookie → redirect to login
    if not user_id:
        return RedirectResponse("/login", status_code=303)

    # Check database for user and role
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute(
        "SELECT user_id, role,name FROM users WHERE user_id = ?",
        (user_id,)
    )
    user = cur.fetchone()
    conn.close()

    # User not found → redirect to login
    if not user:
        return RedirectResponse("/login", status_code=303)

    # Not a doctor → redirect to home
    if user["role"] != "doctor":
        return RedirectResponse("/", status_code=303)

    # Valid doctor
    return {"user_id": user["user_id"], "role": user["role"],"name": user["name"] }


@app.get("/doctor-appointments", response_class=HTMLResponse)
async def doctor_appointments_page(
    request: Request,
    current_user = Depends(get_current_doctor)
):
    if isinstance(current_user, RedirectResponse):
        return current_user

    return templates.TemplateResponse(
        "doctor_appointments.html",
        {
            "request": request,
            "user": current_user,
            "doctor_name": "Dr. Smith"
        }
    )



def get_current_patient(request: Request):
    """
    Dependency: Check if user is logged in and is a patient.
    Returns user dict if valid, otherwise returns RedirectResponse.
    """
    user_id = request.cookies.get("user_id")

    # No login cookie → redirect to login
    if not user_id:
        return RedirectResponse("/login", status_code=303)

    # Check database for user and role
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute(
    "SELECT user_id, role, name FROM users WHERE user_id = ?",
    (user_id,)
)
    user = cur.fetchone()
    conn.close()

    # User not found → redirect to login
    if not user:
        return RedirectResponse("/login", status_code=303)

    # Not a patient → redirect to home (or doctor dashboard if needed)
    if user["role"] != "patient":
        return RedirectResponse("/", status_code=303)

    # Valid patient
    return {
    "user_id": user["user_id"],
    "role": user["role"],
    "name": user["name"]   # 🔥 IMPORTANT
}


# ── Patient Appointments / Booking Page (GET)
@app.get("/patient-appointments", response_class=HTMLResponse)
async def patient_appointments_page(
    request: Request,
    current_user = Depends(get_current_patient)
):
    """
    Serves the patient's appointment booking page.
    - Redirects automatically if not logged in or not a patient
    """
    # If dependency returned a redirect → follow it
    if isinstance(current_user, RedirectResponse):
        return current_user

    return templates.TemplateResponse(
        "doc_pat.html",  # ← your patient booking form file
        {
            "request": request,
            "user": current_user,
            "display_name": current_user.get("name") or current_user.get("username")
        }
    )

@app.get("/appoint")
def show_appointments(request: Request):
    return templates.TemplateResponse("appoint.html", {"request": request})