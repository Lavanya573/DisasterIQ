# DisasterIQ — Full 8-Step Offline Pipeline

Two interfaces, fully connected:

```
Interface 1 (train.py)  →  model.pkl + metrics.json
Interface 2 (app.py)    ←  model.pkl (auto-loaded)
                        ←  form.html (user submits report)
```

---

## Project Structure

```
disasteriq_offline/
├── backend/
│   ├── app.py               ← Flask API — all 8 steps
│   ├── train.py             ← Model training (Interface 1)
│   ├── requirements.txt
│   └── model_store/         ← Filled after training
│       ├── model.pkl
│       └── metrics.json
├── frontend/
│   ├── dashboard.html       ← Model metrics + system status
│   ├── form.html            ← Report form (Interface 2, 8 steps)
│   ├── index.html           ← Live detection
│   ├── styles.css
│   └── script.js
└── README.md
```

---

## Quick Start (3 commands)

```bash
# 1. Install dependencies
cd backend && pip install -r requirements.txt

# 2. Train model (auto-generates demo dataset)
python train.py --data demo --model semantic

# 3. Start backend
python app.py

# 4. Open frontend/form.html in browser
```

---

## Interface 1 — train.py

```bash
python train.py --data demo           --model semantic   # fastest (SBERT + LogReg)
python train.py --data dataset.csv    --model roberta    # best accuracy
python train.py --data dataset.csv    --model lstm       # PyTorch BiLSTM
```

CSV format:
```
text,label
"flood water rising fast near river",flood
"large fire broke out in market area",fire
```

**Supported labels:** flood, fire, earthquake, cyclone, storm, injury, accident, crime, violence, normal

Saves → `model_store/model.pkl` + `model_store/metrics.json`

---

## Interface 2 — 8-Step Pipeline

When user submits the form → `POST /report`:

| Step | Function | What Happens |
|------|----------|-------------|
| 1 | `validate_input()` | name required, location required, phone=10 digits, message required |
| 2 | `analyze_text()` | trained model → Ollama → semantic fallback |
| 3 | `get_dept_contact()` | maps label → department name + email + phone |
| 4 | `detect_severity()` | keyword scan: "explosion/trapped" = critical, "fire/flood" = high |
| 5 | `generate_alert()` | "🚨 CRITICAL: FLOOD at Delhi. Immediate assistance required." |
| 6 | `trigger_notifications()` | email + SMS → dept + admin + user |
| 7 | `play_sound` flag | triggers JS siren + red banner + body flash in browser |
| 8 | JSON response | strict schema with `department_contact`, `play_sound`, `notifications_sent` |

---

## Department Contacts (hardcoded in app.py)

| Disaster | Department | Email | Phone |
|----------|-----------|-------|-------|
| fire, wildfire | Fire Department | firedept@gmail.com | +911234567890 |
| flood | Disaster Management | disaster@gmail.com | +919876543210 |
| earthquake, cyclone, storm, tsunami | Emergency Response Team | ert@gmail.com | +911077000000 |
| injury, accident, building_collapse | Hospital Emergency | hospital@gmail.com | +918765432109 |
| crime, violence | Police Department | police@gmail.com | +916543210987 |

Edit `DEPARTMENT_CONTACTS` dict in `backend/app.py` to change contacts.

---

## Step 8 — Final JSON Schema

```json
{
  "status": "success",
  "prediction": "Disaster",
  "predicted_label": "flood",
  "confidence": 0.89,
  "department": "Disaster Management",
  "department_contact": {
    "email": "disaster@gmail.com",
    "phone": "+919876543210"
  },
  "severity": "high",
  "location": "Delhi",
  "language_detected": "Hinglish",
  "alert_message": "⚠️ HIGH PRIORITY ALERT: FLOOD reported at Delhi...",
  "play_sound": true,
  "notifications_sent": [
    "email_simulated→disaster@gmail.com",
    "sms_simulated→+919876543210",
    "email_simulated→admin@disasteriq.org",
    "sms_simulated→9876543210"
  ],
  "explanation": "...",
  "_engine": "trained_model/semantic"
}
```

**Error response:**
```json
{
  "status": "error",
  "message": "Invalid input. All fields required and phone must be 10 digits."
}
```

---

## Enable Real SMS / Email

In `backend/app.py`, set:
```python
NOTIFICATION_CONFIG = {
    "email_enabled": True,
    "sms_enabled":   True,           # plug Twilio SDK into send_sms()
    "smtp_user":     "you@gmail.com",
    "smtp_password": "your_app_password",
    "admin_email":   "admin@yourorg.com",
}
```

---

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/report` | POST | Full 8-step Interface 2 |
| `/analyze` | POST | Quick text-only analysis |
| `/train-status` | GET | Trained model metrics |
| `/health` | GET | System status |
| `/models` | GET | List Ollama models |
