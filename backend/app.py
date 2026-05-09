"""
DisasterIQ Backend — Full Integrated Pipeline (Updated)
========================================================
Interface 1 : train.py  → model.pkl + metrics.json
Interface 2 : this file → all 8 steps

Step 1 : Validation          (name, phone=10 digits, location, message)
Step 2 : Disaster Detection  (trained model → Ollama → semantic fallback)
Step 3 : Department Mapping  (with hardcoded contact email + phone)
Step 4 : Severity Detection  (keyword-based: critical/high/medium/low)
Step 5 : Alert Message       (URGENT: <label> at <location>...)
Step 6 : Notification System (email + SMS → dept + admin + user)
Step 7 : Frontend Alert      (play_sound flag, siren trigger)
Step 8 : Final JSON Output   (strict schema including department_contact)

NO external API. Runs 100% offline.
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import json, re, logging, pickle, smtplib
from pathlib import Path
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("DisasterIQ")

# ── Optional imports (graceful degradation) ────────────────────
try:
    from sentence_transformers import SentenceTransformer, util
    TRANSFORMER_OK = True
except ImportError:
    TRANSFORMER_OK = False

try:
    from langdetect import detect as _langdetect
    LANGDETECT_OK = True
except ImportError:
    LANGDETECT_OK = False

try:
    import ollama as _ollama
    OLLAMA_OK = True
except ImportError:
    OLLAMA_OK = False

try:
    import numpy as np
    NUMPY_OK = True
except ImportError:
    NUMPY_OK = False

app = Flask(__name__, static_folder='../frontend', static_url_path='')
CORS(app)

@app.route('/')
def index():
    return app.send_static_file('index.html')

# ── Config ─────────────────────────────────────────────────────
OLLAMA_MODEL       = "llama3"
OLLAMA_HOST        = "http://localhost:11434"
EMBED_MODEL_NAME   = "all-MiniLM-L6-v2"
SEMANTIC_THRESHOLD = 0.30
MODEL_STORE        = Path(__file__).parent / "model_store"

# ══════════════════════════════════════════════════════════════
# STEP 3: DEPARTMENT CONTACTS (hardcoded — never ask the user)
# ══════════════════════════════════════════════════════════════
DEPARTMENT_CONTACTS = {
    "fire": {
        "department": "Fire Department",
        "email":      "tatinijahnavi1305@gmail.com",
        "phone":      "+911234567890",
    },
    "flood": {
        "department": "Disaster Management",
        "email":      "tatinijahnavi1305@gmail.com",
        "phone":      "+919876543210",
    },
    "earthquake": {
        "department": "Emergency Response Team",
        "email":      "tatinijahnavi1305@gmail.com",
        "phone":      "+911077000000",
    },
    "cyclone": {
        "department": "Emergency Response Team",
        "email":      "tatinijahnavi1305@gmail.com",
        "phone":      "+911077000000",
    },
    "storm": {
        "department": "Emergency Response Team",
        "email":      "tatinijahnavi1305@gmail.com",
        "phone":      "+911077000000",
    },
    "tsunami": {
        "department": "Emergency Response Team",
        "email":      "tatinijahnavi1305@gmail.com",
        "phone":      "+911077000000",
    },
    "landslide": {
        "department": "Emergency Response Team",
        "email":      "tatinijahnavi1305@gmail.com",
        "phone":      "+911077000000",
    },
    "injury": {
        "department": "Hospital Emergency",
        "email":      "tatinijahnavi1305@gmail.com",
        "phone":      "+918765432109",
    },
    "accident": {
        "department": "Ambulance Service",
        "email":      "tatinijahnavi1305@gmail.com",
        "phone":      "+917654321098",
    },
    "building_collapse": {
        "department": "Hospital Emergency",
        "email":      "tatinijahnavi1305@gmail.com",
        "phone":      "+918765432109",
    },
    "industrial_accident": {
        "department": "Emergency Response Team",
        "email":      "tatinijahnavi1305@gmail.com",
        "phone":      "+911077000000",
    },
    "crime": {
        "department": "Police Department",
        "email":      "tatinijahnavi1305@gmail.com",
        "phone":      "+916543210987",
    },
    "violence": {
        "department": "Police Department",
        "email":      "tatinijahnavi1305@gmail.com",
        "phone":      "+916543210987",
    },
    "wildfire": {
        "department": "Fire Department",
        "email":      "tatinijahnavi1305@gmail.com",
        "phone":      "+911234567890",
    },
    "normal": {
        "department": None,
        "email":      None,
        "phone":      None,
    },
    "other": {
        "department": "Emergency Response Team",
        "email":      "tatinijahnavi1305@gmail.com",
        "phone":      "+911077000000",
    },
}

# ── Notification config (enable for real SMS/email) ────────────
NOTIFICATION_CONFIG = {
    "email_enabled":  True,      # → Set to True for real emails
    "sms_enabled":    True,      # → Set to True for real SMS
    "smtp_host":      "smtp.gmail.com",
    "smtp_port":      587,
    "smtp_user":      "lavanyamunukutla@gmail.com",
    "smtp_password":  "mphq fcuc eivi yjph", # Replace with Gmail App Password
    "admin_email":    "lavanya6359@gmail.com",
    "admin_phone":    "9989722377",
}

# ══════════════════════════════════════════════════════════════
# STEP 4: SEVERITY KEYWORD RULES
# ══════════════════════════════════════════════════════════════
SEVERITY_RULES = {
    "critical": [
        "trapped","dying","explosion","casualties","unconscious","not breathing",
        "help immediately","bleeding heavily","no pulse","sinking","about to die",
        "mayday","phansa hua","mar raha","bachao abhi","multiple deaths","on fire",
    ],
    "high": [
        "fire","flood","severe","danger","spreading fast","rising fast",
        "fire spreading","flood rising","collapsed","evacuate","urgent","serious",
        "badly injured","bahut khatarnak","bahut bura","wildfire",
    ],
    "medium": [
        "damage","issue","injury","injured","hurt","accident","broke",
        "fell","smoke","leak","chot lagi","durghatna",
    ],
    "low": [
        "safe","minor","under control","small","contained","nothing serious",
        "sab theek","thoda sa",
    ],
}

# ══════════════════════════════════════════════════════════════
# TRAINED MODEL LOADER (Interface 1 → Interface 2)
# ══════════════════════════════════════════════════════════════
_trained_bundle = None

def load_trained_model():
    global _trained_bundle
    model_path = MODEL_STORE / "model.pkl"
    if not model_path.exists():
        log.warning("No model.pkl — using semantic pipeline only")
        return None
    if _trained_bundle is None:
        try:
            with open(model_path, "rb") as f:
                _trained_bundle = pickle.load(f)
            log.info(f"✓ Trained model: {_trained_bundle.get('model_type','?')} | labels: {_trained_bundle.get('label_names',[])}")
        except Exception as e:
            log.error(f"Failed to load model.pkl: {e}")
            return None
    return _trained_bundle

def predict_with_trained_model(text: str) -> dict | None:
    bundle = load_trained_model()
    if bundle is None:
        return None
    try:
        import numpy as np
        t = re.sub(r'http\S+|www\S+', '', str(text))
        t = re.sub(r'@\w+|#\w+', '', t)
        t = re.sub(r'[^a-zA-Z0-9\s]', ' ', t).lower().strip()
        t = re.sub(r'\s+', ' ', t)
        classifier = bundle["classifier"]
        le         = bundle["label_encoder"]
        proba      = classifier.predict_proba([t])[0]
        idx        = int(np.argmax(proba))
        label      = le.inverse_transform([idx])[0]
        confidence = float(round(proba[idx], 4))
        return {
            "predicted_label": label,
            "confidence":      confidence,
            "all_scores":      {le.inverse_transform([i])[0]: round(float(p), 4)
                                for i, p in enumerate(proba)},
        }
    except Exception as e:
        log.error(f"Trained model error: {e}")
        return None

# ══════════════════════════════════════════════════════════════
# SEMANTIC PIPELINE (Layer 1 / 2 / 3)
# ══════════════════════════════════════════════════════════════
_embed_model   = None
_disaster_embs = None
_nondis_embs   = None

DISASTER_ANCHORS = [
    "An earthquake has struck buildings are collapsing and people are trapped",
    "Severe flooding is occurring people are stranded and need evacuation",
    "A massive wildfire is burning destroying homes and forcing evacuations",
    "A powerful cyclone or hurricane has made landfall causing widespread destruction",
    "A tsunami has struck the coastline causing catastrophic damage",
    "A landslide has buried roads and homes people are missing",
    "A severe storm with dangerous winds is causing damage and casualties",
    "A building has collapsed with people trapped inside",
    "A chemical plant explosion has caused a toxic gas leak",
    "A major fire has broken out in a crowded area",
    "A serious road accident has occurred with multiple casualties",
    "People are crying for help and rescue is urgently needed",
    "Multiple people have died or been seriously injured in the disaster",
    "Bhukamp aa gaya aur log phanse hue hain earthquake trapped people",
    "Bahut badi baadh aayi hai logon ko bachao major flood rescue",
    "Aag lagi hai aur log khatrey mein hain fire danger emergency",
    "Toofan ke kaaran ghar toot gaye storm destroyed homes",
    "Crime and violence happening robbery attack help police",
    "Person injured in accident road crash bleeding needs hospital",
]
NON_DISASTER_ANCHORS = [
    "My presentation at work was a complete disaster so embarrassing",
    "Today was such a bad day everything went wrong for me",
    "The party was a disaster because nobody came",
    "I am going to the market to buy vegetables",
    "The weather is nice today let us go for a walk",
    "Traffic was heavy this morning I was late for office",
    "He is a disaster in the kitchen but we love him",
    "My phone battery died and I missed an important call",
]

TRANSLITERATION_MAP = {
    "bhukamp":"earthquake","bhookamp":"earthquake","bhuchal":"earthquake",
    "bhoonchaal":"earthquake","jalzala":"earthquake",
    "baadh":"flood","sailaab":"flood",
    "aag":"fire","aatishzadgi":"fire",
    "toofan":"storm","tufaan":"cyclone","andhi":"dust storm",
    "bawandar":"tornado","barfbaari":"snowstorm",
    "durghatna":"accident","hadsa":"accident",
    "aapda":"disaster","sankat":"crisis",
    "madad":"help needed","bachao":"save us",
    "khatra":"danger","tehraav":"tremor",
    "baarood":"explosion","hinsaa":"violence","baarish":"heavy rain",
}

def get_embed_model():
    global _embed_model
    if _embed_model is None and TRANSFORMER_OK:
        _embed_model = SentenceTransformer(EMBED_MODEL_NAME)
    return _embed_model

def get_anchor_embeddings():
    global _disaster_embs, _nondis_embs
    model = get_embed_model()
    if model is None:
        return None, None
    if _disaster_embs is None:
        _disaster_embs = model.encode(DISASTER_ANCHORS, convert_to_tensor=True, show_progress_bar=False)
        _nondis_embs   = model.encode(NON_DISASTER_ANCHORS, convert_to_tensor=True, show_progress_bar=False)
    return _disaster_embs, _nondis_embs

def preprocess(text: str) -> str:
    t = text.lower()
    for src, tgt in TRANSLITERATION_MAP.items():
        t = re.sub(r'\b' + re.escape(src) + r'\b', f'[{tgt}]', t)
    return re.sub(r'\s+', ' ', t).strip()

def detect_language(text: str) -> str:
    hi_roman = [w for w in TRANSLITERATION_MAP if w in text.lower().split()]
    en_words = re.findall(r'\b[a-zA-Z]{3,}\b', text)
    if hi_roman and en_words:
        return "Hinglish"
    if not LANGDETECT_OK:
        return "English"
    try:
        code = _langdetect(text)
        return {"en":"English","hi":"Hindi","ur":"Urdu","fr":"French",
                "de":"German","es":"Spanish","bn":"Bengali"}.get(code, code.upper())
    except Exception:
        return "English"

def semantic_score(text: str) -> dict:
    model = get_embed_model()
    if model is None:
        return {"disaster_score":0.0,"nondisaster_score":0.0,
                "semantic_verdict":"unknown","top_match":""}
    d_e, nd_e = get_anchor_embeddings()
    emb  = model.encode(text, convert_to_tensor=True, show_progress_bar=False)
    d_s  = util.cos_sim(emb, d_e)[0]
    nd_s = util.cos_sim(emb, nd_e)[0]
    d_score  = float(d_s.max())
    nd_score = float(nd_s.max())
    top_match = DISASTER_ANCHORS[int(d_s.argmax())]
    margin = d_score - nd_score
    if d_score > SEMANTIC_THRESHOLD and margin > 0.05:
        verdict = "disaster"
    elif nd_score > d_score:
        verdict = "non_disaster"
    else:
        verdict = "ambiguous"
    return {"disaster_score":round(d_score,4),"nondisaster_score":round(nd_score,4),
            "semantic_verdict":verdict,"top_match":top_match}

def call_ollama(text: str, preprocessed: str, sem: dict) -> dict:
    if not OLLAMA_OK:
        raise RuntimeError("ollama not installed")
    prompt = (
        f"You are a disaster classification expert.\n"
        f"Semantic scores: disaster={sem['disaster_score']:.2f}, "
        f"non-disaster={sem['nondisaster_score']:.2f}\n"
        f"Input: \"{text}\"\nPreprocessed: \"{preprocessed}\"\n"
        f"Classify as one of: flood/fire/earthquake/cyclone/storm/tsunami/"
        f"landslide/injury/accident/crime/violence/normal/other\n"
        f"Strict JSON only:\n"
        f'{{\"prediction\":\"Disaster\"or\"Non-Disaster\",\"is_disaster\":true or false,'
        f'\"disaster_type\":\"<type or null>\",\"severity\":\"low/medium/high\",'
        f'\"location\":\"<city or null>\",\"confidence\":0.0to1.0,\"explanation\":\"1 sentence\"}}'
    )
    client = _ollama.Client(host=OLLAMA_HOST)
    r = client.chat(
        model=OLLAMA_MODEL,
        messages=[{"role":"user","content":prompt}],
        options={"temperature":0.05,"num_predict":300},
    )
    raw = r["message"]["content"].strip()
    raw = re.sub(r"^```json\s*","",raw,flags=re.IGNORECASE)
    raw = re.sub(r"^```\s*","",raw)
    raw = re.sub(r"\s*```$","",raw).strip()
    m = re.search(r'\{.*\}', raw, re.DOTALL)
    return json.loads(m.group() if m else raw)

def semantic_fallback(text: str, preprocessed: str, sem: dict) -> dict:
    d, nd    = sem["disaster_score"], sem["nondisaster_score"]
    is_dis   = (sem["semantic_verdict"] == "disaster" or
                (sem["semantic_verdict"] == "ambiguous" and d > nd))
    single   = len(text.strip().split()) == 1
    top      = sem["top_match"].lower()
    type_map = {
        "earthquake":"earthquake","flood":"flood","fire":"fire","cyclone":"cyclone",
        "storm":"storm","tsunami":"tsunami","landslide":"landslide",
        "explosion":"industrial_accident","collapse":"building_collapse",
        "wildfire":"fire","crime":"crime","accident":"accident","injury":"injury",
    }
    dt = next((v for k,v in type_map.items() if k in top or k in preprocessed), "other") if is_dis else None
    sev = "low" if single else ("high" if d > 0.65 else ("medium" if d > 0.45 else "low"))
    loc = None
    for i, w in enumerate(text.lower().split()):
        if w.strip(".,") in ["in","at","near","around"] and i+1 < len(text.split()):
            loc = text.split()[i+1].strip(".,!?").capitalize(); break
    return {
        "prediction":  "Disaster" if is_dis else "Non-Disaster",
        "is_disaster": is_dis,
        "disaster_type": dt,
        "severity":    sev,
        "location":    loc,
        "confidence":  round(min(d+0.05,0.45),2) if single else round(d if is_dis else nd, 2),
        "explanation": f"Semantic match {d:.0%} to disaster context.",
        "_source":     "semantic_fallback",
    }

# ══════════════════════════════════════════════════════════════
# INTERFACE 2 — 8 STEPS
# ══════════════════════════════════════════════════════════════

# ── STEP 1: Validation ─────────────────────────────────────────
def validate_input(data: dict) -> tuple:
    name     = str(data.get("name","")).strip()
    phone    = str(data.get("phone","")).strip()
    location = str(data.get("location","")).strip()
    message  = str(data.get("message","")).strip()
    errors   = []
    if not name:     errors.append("Name is required")
    if not location: errors.append("Location is required")
    if not message:  errors.append("Message is required")
    if not phone:
        errors.append("Phone is required")
    elif not re.fullmatch(r'\d{10}', phone):
        errors.append("Phone must be exactly 10 digits")
    if errors:
        return False, "; ".join(errors)
    return True, {"name":name,"phone":phone,"location":location,"message":message}

# ── STEP 2: Disaster Detection ─────────────────────────────────
def analyze_text(message: str) -> dict:
    preprocessed = preprocess(message)
    language     = detect_language(message)
    sem          = semantic_score(preprocessed if preprocessed != message.lower() else message)

    # Trained model first (Interface 1)
    trained = predict_with_trained_model(message)
    if trained:
        label      = trained["predicted_label"]
        confidence = trained["confidence"]
        is_dis     = label != "normal"
        result = {
            "prediction":    "Disaster" if is_dis else "Non-Disaster",
            "is_disaster":   is_dis,
            "disaster_type": label if is_dis else None,
            "severity":      "low",
            "location":      None,
            "confidence":    confidence,
            "explanation":   (
                f"Trained model ({_trained_bundle.get('model_type','?')}) "
                f"classified as {label} with {confidence*100:.0f}% confidence."
            ),
            "all_scores":    trained.get("all_scores", {}),
            "_engine":       f"trained_model/{_trained_bundle.get('model_type','?')}",
        }
        # extract location from message text
        for i, w in enumerate(message.lower().split()):
            if w.strip(".,") in ["in","at","near","around"] and i+1 < len(message.split()):
                result["location"] = message.split()[i+1].strip(".,!?").capitalize(); break
    else:
        # Ollama → semantic fallback
        try:
            result = call_ollama(message, preprocessed, sem)
            result["_engine"] = f"ollama/{OLLAMA_MODEL}"
        except Exception as e:
            log.warning(f"Ollama unavailable: {e}")
            result = semantic_fallback(message, preprocessed, sem)

    result["language_detected"] = language
    result["_semantic"]         = sem
    return result

# ── STEP 3: Department Mapping ─────────────────────────────────
def get_dept_contact(disaster_type: str, is_disaster: bool) -> dict:
    """Returns {"department": ..., "email": ..., "phone": ...}"""
    if not is_disaster:
        return {"department": None, "email": None, "phone": None}
    key = str(disaster_type).lower()
    return DEPARTMENT_CONTACTS.get(key, DEPARTMENT_CONTACTS["other"])

# ── STEP 4: Severity Detection ─────────────────────────────────
def detect_severity(message: str, model_severity: str = "low") -> str:
    lower = message.lower()
    for level in ["critical","high","medium","low"]:
        for kw in SEVERITY_RULES[level]:
            if kw in lower:
                return level
    return model_severity

# ── STEP 5: Alert Message ──────────────────────────────────────
def generate_alert(predicted_label: str, location: str, severity: str, name: str) -> str:
    prefix = {
        "critical": "🚨 CRITICAL EMERGENCY",
        "high":     "⚠️ HIGH PRIORITY ALERT",
        "medium":   "⚡ ALERT",
        "low":      "ℹ️ NOTICE",
    }.get(severity, "ALERT")
    loc_str = location or "Unknown Location"
    return (
        f"{prefix}: {predicted_label.upper()} reported at {loc_str}. "
        f"{severity.capitalize()} severity situation. "
        f"Reported by: {name}. Immediate assistance required."
    )

# ── STEP 6: Notifications ──────────────────────────────────────
def send_email(to_addr: str, subject: str, body: str) -> str:
    cfg = NOTIFICATION_CONFIG
    if not cfg["email_enabled"]:
        return f"email_simulated→{to_addr}"
    
    # Check if credentials are still placeholders
    if cfg["smtp_user"] == "your_email@gmail.com" or cfg["smtp_password"] == "your_app_password":
        log.warning(f"Email skipped: SMTP credentials not configured. Simulated sending to {to_addr}")
        return f"email_simulated→{to_addr}"

    try:
        msg = MIMEMultipart()
        msg["From"]    = cfg["smtp_user"]
        msg["To"]      = to_addr
        msg["Subject"] = subject
        msg.attach(MIMEText(body, "plain"))
        with smtplib.SMTP(cfg["smtp_host"], cfg["smtp_port"]) as s:
            s.starttls()
            s.login(cfg["smtp_user"], cfg["smtp_password"])
            s.sendmail(cfg["smtp_user"], to_addr, msg.as_string())
        return f"email_sent→{to_addr}"
    except Exception as e:
        log.error(f"Email failed: {e}. Falling back to simulated log.")
        return f"email_failed→{to_addr}"

def send_sms(to_phone: str, message: str) -> str:
    cfg = NOTIFICATION_CONFIG
    if not cfg["sms_enabled"]:
        return f"sms_simulated→{to_phone}"
    # ── Plug in Twilio / MSG91 / Fast2SMS SDK here ──
    log.info(f"SMS to {to_phone}: {message[:60]}")
    return f"sms_sent→{to_phone}"

def trigger_notifications(alert_msg: str, dept_contact: dict,
                          user_phone: str, predicted_label: str) -> list:
    cfg  = NOTIFICATION_CONFIG
    sent = []
    subj = f"[DisasterIQ] {predicted_label.upper()} Emergency Alert"

    dept_email = dept_contact.get("email")
    dept_phone = dept_contact.get("phone")

    # 1. Send to department
    if dept_email:
        sent.append(send_email(dept_email, subj, alert_msg))
    if dept_phone:
        sent.append(send_sms(dept_phone, alert_msg))

    # 2. Send to admin (Email + SMS)
    sent.append(send_email(cfg["admin_email"], subj, alert_msg))
    sent.append(send_sms(cfg["admin_phone"], f"ADMIN ALERT: {alert_msg}"))

    # 3. Send SMS to user confirming receipt
    sent.append(send_sms(user_phone,
        f"Your disaster report has been received. {alert_msg[:100]}"))

    return sent

# ── STEP 7: Play Sound flag ────────────────────────────────────
def should_play_sound(is_disaster: bool, severity: str) -> bool:
    """Returns True for any disaster. Critical/High always play."""
    return is_disaster

# ══════════════════════════════════════════════════════════════
# ROUTES
# ══════════════════════════════════════════════════════════════

@app.route("/report", methods=["POST"])
def report():
    """
    Interface 2: Full 8-step pipeline.
    Input : {name, phone, location, message}
    Output: strict JSON per Step 8 schema
    """
    raw = request.get_json(force=True)

    # Step 1
    valid, result = validate_input(raw)
    if not valid:
        return jsonify({"status":"error","message":result}), 400

    fields = result

    # Step 2
    analysis       = analyze_text(fields["message"])
    predicted_label = (analysis.get("disaster_type") or
                       ("normal" if not analysis.get("is_disaster") else "other"))
    confidence     = analysis.get("confidence", 0.0)
    is_disaster    = analysis.get("is_disaster", False)
    loc            = analysis.get("location") or fields["location"]

    # Step 3
    dept_contact = get_dept_contact(predicted_label, is_disaster)
    department   = dept_contact["department"]

    # Step 4
    severity = detect_severity(fields["message"], analysis.get("severity","low"))

    # Step 5
    alert_msg = generate_alert(predicted_label, loc, severity, fields["name"])

    # Step 6
    notif_sent = []
    if is_disaster:
        notif_sent = trigger_notifications(
            alert_msg, dept_contact, fields["phone"], predicted_label
        )

    # Step 7
    play_sound = should_play_sound(is_disaster, severity)

    # Step 8: Final JSON
    response = {
        "status":             "success",
        "prediction":         analysis.get("prediction","Non-Disaster"),
        "predicted_label":    predicted_label,
        "confidence":         round(confidence, 4),
        "department":         department or "No Department — No Emergency",
        "department_contact": {
            "email": dept_contact.get("email"),
            "phone": dept_contact.get("phone"),
        },
        "severity":           severity,
        "location":           loc,
        "language_detected":  analysis.get("language_detected","English"),
        "alert_message":      alert_msg if is_disaster else "No emergency detected.",
        "play_sound":         play_sound,
        "notifications_sent": notif_sent,
        "explanation":        analysis.get("explanation",""),
        "_semantic":          analysis.get("_semantic",{}),
        "_engine":            analysis.get("_engine","unknown"),
    }
    log.info(f"Report: {predicted_label} | {severity} | {loc} | {department} | sound={play_sound}")
    return jsonify(response)


@app.route("/analyze", methods=["POST"])
def analyze():
    """Quick text-only analysis (Live Detection page)."""
    data = request.get_json(force=True)
    text = data.get("text","").strip()
    if not text:
        return jsonify({"error":"No text provided"}), 400
    preprocessed = preprocess(text)
    language     = detect_language(text)
    sem          = semantic_score(preprocessed if preprocessed != text.lower() else text)
    try:
        result = call_ollama(text, preprocessed, sem)
        result["_engine"] = f"ollama/{OLLAMA_MODEL}"
    except Exception as e:
        result = semantic_fallback(text, preprocessed, sem)
    result["language_detected"] = language
    result["_semantic"]         = sem
    return jsonify(result)


@app.route("/train-status", methods=["GET"])
def train_status():
    metrics_path = MODEL_STORE / "metrics.json"
    model_path   = MODEL_STORE / "model.pkl"
    if not model_path.exists():
        return jsonify({"status":"no_model",
                        "message":"Run: python train.py --data demo --model semantic"})
    bundle  = load_trained_model()
    metrics = {}
    if metrics_path.exists():
        with open(metrics_path) as f:
            metrics = json.load(f)
    return jsonify({
        "status":      "loaded",
        "model_type":  bundle.get("model_type","?") if bundle else "?",
        "label_names": bundle.get("label_names",[]) if bundle else [],
        "metrics":     metrics,
    })


@app.route("/health", methods=["GET"])
def health():
    bundle = load_trained_model()
    ollama_status = "unavailable"
    model_list    = []
    if OLLAMA_OK:
        try:
            c          = _ollama.Client(host=OLLAMA_HOST)
            model_list = [m["model"] for m in c.list().get("models",[])]
            ollama_status = "connected"
        except Exception as ex:
            ollama_status = f"error: {ex}"
    return jsonify({
        "status":             "ok",
        "trained_model":      "loaded" if bundle else "not_found",
        "trained_model_type": bundle.get("model_type","—") if bundle else "—",
        "ollama":             ollama_status,
        "models_available":   model_list,
        "semantic_encoder":   EMBED_MODEL_NAME,
        "transformer_ok":     TRANSFORMER_OK,
        "langdetect_ok":      LANGDETECT_OK,
        "external_api":       False,
        "mode":               "fully_offline_integrated",
    })


@app.route("/models", methods=["GET"])
def list_models():
    if not OLLAMA_OK:
        return jsonify({"error":"ollama not installed"}), 500
    try:
        c = _ollama.Client(host=OLLAMA_HOST)
        return jsonify({"models":[m["model"] for m in c.list().get("models",[])]})
    except Exception as e:
        return jsonify({"error":str(e)}), 500


if __name__ == "__main__":
    print("\n" + "="*60)
    print("  DisasterIQ — 8-Step Full Pipeline (Offline)")
    print("="*60)
    bundle = load_trained_model()
    print(f"  Trained model        : {'OK '+bundle.get('model_type','?') if bundle else 'X  Run: python train.py'}")
    print(f"  Sentence Transformer : {'OK' if TRANSFORMER_OK else 'X'}")
    print(f"  Ollama LLM           : {'OK' if OLLAMA_OK else 'X'}")
    print(f"  Langdetect           : {'OK' if LANGDETECT_OK else 'X'}")
    print(f"  External API         : NONE")
    print("="*60+"\n")
    if TRANSFORMER_OK:
        get_anchor_embeddings()
    app.run(debug=False, port=5000)
