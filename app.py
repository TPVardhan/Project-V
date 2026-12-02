import os
import sqlite3
import time
from datetime import datetime

import requests
from requests.exceptions import RequestException
from flask import Flask, render_template, request, jsonify, g
from dotenv import load_dotenv
from google import genai
from apscheduler.schedulers.background import BackgroundScheduler
import json

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = "gemini-2.5-flash"

# Absolute path so the DB is always found regardless of working directory.
DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "project_v.db")

# Public URL used by the keep-alive ping. Render sets RENDER_EXTERNAL_URL
# automatically; you can also set APP_URL manually in Render's env vars.
RENDER_EXTERNAL_URL = os.getenv("RENDER_EXTERNAL_URL") or os.getenv("APP_URL")

if not GEMINI_API_KEY:
    print("WARNING: GEMINI_API_KEY is not set — AI parse and URL-resolve will fail silently.")

app = Flask(__name__)
app.secret_key = os.getenv("FLASK_SECRET_KEY", "project-v-secret-key-change-me")

client = genai.Client(api_key=GEMINI_API_KEY, vertexai=False)

# Scheduler is started here for dev (python app.py).
# Under Gunicorn, gunicorn.conf.py post_fork restarts it in the worker
# because threads do not survive os.fork().
scheduler = BackgroundScheduler()
scheduler.start()

# ---------- SIMPLE TEXT HELPERS (INTENT MATCHING) ----------

STOPWORDS = {
    "the", "a", "an", "of", "for", "to", "and", "or", "in", "on",
    "at", "by", "with", "from", "is", "are", "was", "were",
    "this", "that", "these", "those"
}

def text_to_tokens(text: str):
    if not text:
        return set()
    text = text.lower()
    for ch in [",", ".", ":", ";", "!", "?", "(", ")", "[", "]", "{", "}", "-", "–", "—", "/", "\\", "|"]:
        text = text.replace(ch, " ")
    raw_tokens = text.split()
    tokens = {t for t in raw_tokens if t and t not in STOPWORDS}
    return tokens

def keyword_matches_page(keyword: str, page_text: str, threshold: float = 0.6) -> bool:
    """
    Foolproof keyword matching that works for ANY website:
    - Movies, exams, products, anything
    - Handles partial matches (e.g., "Anaconda 2025" matches even if year is separate)
    - Gives bonus points for intent words (release, notify, available, etc.)
    """
    if not keyword or not page_text:
        return False

    kw_tokens = text_to_tokens(keyword)
    if not kw_tokens:
        return False
    
    page_tokens = text_to_tokens(page_text)

    overlap = kw_tokens.intersection(page_tokens)
    
    if not overlap:
        return False

    ratio = len(overlap) / len(kw_tokens)

    # EXPANDED important tokens for ANY use case (exams + movies + products)
    important = {
        # Exams
        "ssc", "upsc", "cgl", "chsl", "tier", "mains", "prelims",
        "result", "results", "notification", "interview", "schedule",
        "admit", "card", "hall", "ticket",
        # Movies & Entertainment
        "release", "released", "now", "showing", "available", "watch",
        "streaming", "premiere", "launch", "book", "tickets",
        # General Commerce
        "buy", "order", "alert", "notify", "price", "stock",
        "in stock", "available", "sold", "offer"
    }
    
    important_overlap = important.intersection(overlap)

    # Any 4-digit number is probably a year (2025, etc.)
    has_year = any(t.isdigit() and len(t) == 4 for t in overlap)

    # FOOLPROOF: If we matched the main keyword + any intent word, trigger it
    # This works for: "Anaconda 2025" when page has "Anaconda" + "release"
    if important_overlap and ratio >= 0.4:
        return True

    # If main keyword present + year present, trigger (even without intent words)
    if has_year and ratio >= 0.4:
        return True

    # Otherwise require lower threshold (was 0.6, now 0.5 for real websites)
    return ratio >= 0.5


# ---------- DATABASE HELPERS ----------

def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH, check_same_thread=False)
        g.db.row_factory = sqlite3.Row
    return g.db

@app.teardown_appcontext
def close_db(error):
    db = g.pop("db", None)
    if db is not None:
        db.close()

def init_db():
    db = get_db()
    db.execute(
        """
        CREATE TABLE IF NOT EXISTS automations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            description TEXT NOT NULL,
            url TEXT,
            keyword TEXT,
            frequency_minutes INTEGER DEFAULT 15,
            contact TEXT,
            status TEXT DEFAULT 'active',          -- active / completed / paused
            last_checked TEXT,
            last_status TEXT DEFAULT 'pending',    -- pending / not_found / triggered / error / http_xxx
            keywords_json TEXT
        )
        """
    )

    db.execute(
        """
        CREATE TABLE IF NOT EXISTS notifications (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            automation_id INTEGER,
            message TEXT NOT NULL,
            created_at TEXT NOT NULL,
            is_read INTEGER DEFAULT 0,
            FOREIGN KEY (automation_id) REFERENCES automations(id)
        )
        """
    )
    db.commit()

# ---------- OPENAI PARSER ----------

def parse_automation_instruction(instruction: str, user_freq: int | None = None):
    """
    Parse the natural language instruction into structured fields.
    If user_freq is provided, the model is allowed to suggest a value,
    but the caller can still override it with user_freq later.
    """
    freq_hint = f"User suggested frequency_minutes: {user_freq}." if user_freq else "No explicit user frequency given."

    prompt = f"""
You are a helper that converts ONE automation sentence into simple JSON for web-page checking.

Return ONLY JSON, no explanation, with exactly:
{{
  "site_domain": "example.com",
  "topic": "short description of what to watch for",
  "url": "https://example.com/page",
  "main_keyword": "the single most important phrase to detect",
  "backup_keywords": ["alternative phrase 1", "alternative phrase 2"],
  "frequency_minutes": 5
}}

Rules:
- "site_domain": official website domain if known from the text
  - UPSC -> "upsc.gov.in"
  - SSC -> "ssc.nic.in"
  - BookMyShow -> "in.bookmyshow.com"
  - If you are not sure, guess the most likely official domain.
- "topic": 5–15 words summarising what the user wants.
- "url": if a very likely page is obvious, give it; otherwise use "https://example.com".
- "main_keyword": phrase that appears (or is very likely) in HTML when event is true.
- "backup_keywords": 2–5 short variations (2–6 words).
- "frequency_minutes": use {freq_hint} If none, pick between 10 and 30.

User instruction:
"{instruction}"
"""
    try:
        resp = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config={"temperature": 0.1},
        )
        content = resp.text.strip()
        if content.startswith("```"):
            content = content.strip("`")
            if content.lower().startswith("json"):
                content = content[4:].strip()
        data = json.loads(content)

        site_domain = data.get("site_domain")
        topic = data.get("topic")
        url = data.get("url")
        main_keyword = data.get("main_keyword")
        backup_keywords = data.get("backup_keywords") or []
        freq = data.get("frequency_minutes", 15)

        if not isinstance(freq, int):
            freq = 15
        if not isinstance(backup_keywords, list):
            backup_keywords = []

        # UPSC special case
        if site_domain and site_domain.lower() == "upsc.gov.in":
            topic_text = (topic or "").lower()
            if "interview" in topic_text:
                precise = "Interview Schedule: Civil Services (Main) Examination, 2025"
                main_keyword = precise
                if precise not in backup_keywords:
                    backup_keywords.append(precise)

        return {
            "site_domain": site_domain,
            "topic": topic,
            "url": url,
            "main_keyword": main_keyword,
            "backup_keywords": backup_keywords,
            "frequency_minutes": freq,
        }
    except Exception as e:
        print(f"[PARSE] Failed to parse automation instruction: {e}")
        return {
            "site_domain": None,
            "topic": instruction,
            "url": None,
            "main_keyword": instruction,
            "backup_keywords": [],
            "frequency_minutes": user_freq if isinstance(user_freq, int) else 15,
        }

def resolve_initial_url(site_domain: str, topic: str) -> str | None:
    if not site_domain:
        return None

    domain = site_domain.lower()
    topic_text = (topic or "").lower()

    if "upsc.gov.in" in domain and "interview" in topic_text:
        return "https://upsc.gov.in/exams-related-info/interview-schedule"

    return f"https://{domain.rstrip('/')}"

def resolve_url_for_automation(description: str, keywords_json: str) -> str | None:
    """
    Ask Gemini to determine the best URL to monitor when none was specified at creation.
    Returns a URL string, or None if the model can't determine one.
    """
    extra_context = ""
    if keywords_json:
        try:
            kw_data = json.loads(keywords_json)
            main_kw = kw_data.get("main_keyword", "")
            if main_kw:
                extra_context = f"\nMain keyword to watch for: {main_kw}"
        except Exception:
            pass

    prompt = f"""You are helping a web monitoring system. Given the task description below, return the single best URL to monitor.

Rules:
- Return ONLY a valid URL starting with https://, no explanation, no JSON, no markdown.
- Pick the most specific official page if known (e.g. results page, schedule page, product page).
- If unsure of the exact page, return the official homepage of the relevant site.
- Do NOT return https://example.com or any placeholder URL.

Task: "{description}"{extra_context}
"""
    try:
        resp = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config={"temperature": 0.0},
        )
        # Take the first token in case the model adds trailing text
        candidate = resp.text.strip().split()[0]
        if (candidate.startswith("http://") or candidate.startswith("https://")) and "example.com" not in candidate:
            return candidate
        print(f"[URL-RESOLVE] Model returned unusable value: {resp.text.strip()!r}")
        return None
    except Exception as e:
        print(f"[URL-RESOLVE] Gemini call failed: {e}")
        return None

# ---------- REAL HTTP CHECKER + NOTIFICATIONS ----------

def create_notification(db, automation_row, message):
    now_iso = datetime.utcnow().isoformat()
    db.execute(
        """
        INSERT INTO notifications (automation_id, message, created_at, is_read)
        VALUES (?, ?, ?, 0)
        """,
        (automation_row["id"], message, now_iso),
    )

def _fetch_url_with_retry(url: str, timeout: int = 8, max_tries: int = 2):
    """
    Try fetching the URL up to max_tries times before giving up.
    Returns (resp, error_flag). error_flag is True only if all tries failed.
    """
    last_exc = None
    for attempt in range(max_tries):
        try:
            resp = requests.get(
                url,
                timeout=timeout,
                headers={
                    "User-Agent": "Mozilla/5.0 (compatible; Project-V/1.0)"
                },
            )
            return resp, False
        except RequestException as e:
            last_exc = e
    # All attempts failed
    return last_exc, True

def extract_keywords_from_text(text: str) -> list:
    """Extract main keywords from description text."""
    if not text:
        return []
    tokens = text_to_tokens(text)
    # Filter to words that are 3+ characters (meaningful words)
    keywords = [t for t in tokens if len(t) >= 3]
    return keywords[:5]  # Return top 5


# automation id -> time.monotonic() of its last check (in-process).
_last_run: dict[int, float] = {}


def _is_due(automation_id: int, frequency_minutes) -> bool:
    """Respect each automation's own frequency; the scheduler ticks every minute."""
    try:
        freq = max(1, int(frequency_minutes or 15))
    except (TypeError, ValueError):
        freq = 15
    last = _last_run.get(automation_id)
    return last is None or (time.monotonic() - last) >= freq * 60 - 5


def check_automations():
    print("CHECK_AUTOMATIONS RUNNING")

    with app.app_context():
        db = get_db()
        rows = db.execute(
            "SELECT * FROM automations WHERE status = 'active'"
        ).fetchall()

        now_iso = datetime.utcnow().isoformat()

        for row in rows:
            if not _is_due(row["id"], row["frequency_minutes"]):
                continue
            _last_run[row["id"]] = time.monotonic()

            url = row["url"]
            single_keyword = row["keyword"]
            keywords_json = row["keywords_json"]

            all_keywords = []

            if keywords_json:
                try:
                    payload = json.loads(keywords_json)
                    mk = payload.get("main_keyword")
                    bks = payload.get("backup_keywords") or []
                    if mk:
                        all_keywords.append(mk)
                    for k in bks:
                        if isinstance(k, str):
                            all_keywords.append(k)
                except Exception:
                    pass

            if not all_keywords and single_keyword:
                all_keywords.append(single_keyword)

            # FOOLPROOF FIX: If keywords still empty, extract from description
            if not all_keywords:
                extracted = extract_keywords_from_text(row["description"])
                if extracted:
                    all_keywords.extend(extracted)

            # --- URL resolution ---
            if not url:
                print(f"[AUTO #{row['id']}] No URL set — calling AI to resolve for: {row['description'][:80]!r}")
                resolved = resolve_url_for_automation(row["description"], keywords_json)
                if resolved:
                    print(f"[AUTO #{row['id']}] URL resolved to: {resolved}")
                    db.execute(
                        "UPDATE automations SET url = ?, last_checked = ? WHERE id = ?",
                        (resolved, f"URL auto-resolved to {resolved} at {now_iso}", row["id"]),
                    )
                    db.commit()
                    url = resolved
                else:
                    msg = f"No URL — AI could not resolve one at {now_iso}. Will retry next check."
                    print(f"[AUTO #{row['id']}] {msg}")
                    db.execute(
                        "UPDATE automations SET last_status = 'no_url', last_checked = ? WHERE id = ?",
                        (msg, row["id"]),
                    )
                    db.commit()
                    continue

            if not all_keywords:
                msg = f"No keywords to match at {now_iso}"
                print(f"[AUTO #{row['id']}] {msg}")
                db.execute(
                    "UPDATE automations SET last_status = 'no_keywords', last_checked = ? WHERE id = ?",
                    (msg, row["id"]),
                )
                db.commit()
                continue

            matched_keyword = None

            try:
                resp, failed = _fetch_url_with_retry(url, timeout=8, max_tries=2)

                if failed:
                    last_status = "error"
                    last_checked = f"Network error at {now_iso}"
                else:
                    if isinstance(resp, requests.Response) and resp.status_code == 200:
                        body_text = resp.text
                        body_lower = body_text.lower()

                        found = False

                        for k in all_keywords:
                            if not isinstance(k, str):
                                continue
                            key_lower = k.lower().strip()
                            if key_lower and key_lower in body_lower:
                                found = True
                                matched_keyword = k
                                break

                        if not found:
                            is_example = "example.com" in (url or "").lower()
                            demo_threshold = 0.3 if is_example else 0.6

                            for k in all_keywords:
                                if keyword_matches_page(k, body_text, threshold=demo_threshold):
                                    found = True
                                    matched_keyword = k
                                    break

                        if found:
                            last_status = "triggered"
                            last_checked = f"Keyword FOUND ({matched_keyword}) at {now_iso}"
                        else:
                            last_status = "not_found"
                            last_checked = f"Checked at {now_iso}, not found"
                    else:
                        status_code = getattr(resp, "status_code", "unknown")
                        last_status = f"http_{status_code}"
                        last_checked = f"HTTP error {status_code} at {now_iso}"

            except Exception as e:
                print(f"[AUTO #{row['id']}] Unexpected error: {e}")
                last_status = "error"
                last_checked = f"Unexpected error at {now_iso}: {e}"

            previous_state = row["status"]
            previous_last_status = row["last_status"]

            if last_status == "triggered" and previous_state == "active":
                msg = f"Automation #{row['id']}: keyword found"
                detail_keyword = matched_keyword if matched_keyword else all_keywords[0]
                detail = f"{detail_keyword} @ {url}"
                create_notification(db, row, f"{msg}||{detail}")

                db.execute(
                    """
                    UPDATE automations
                    SET status = 'completed',
                        last_status = ?,
                        last_checked = ?
                    WHERE id = ?
                    """,
                    (last_status, last_checked, row["id"]),
                )
            else:
                if previous_last_status == "pending" and last_status not in ("triggered", "not_found"):
                    db.execute(
                        """
                        UPDATE automations
                        SET last_checked = ?
                        WHERE id = ?
                        """,
                        (last_checked, row["id"]),
                    )
                else:
                    db.execute(
                        """
                        UPDATE automations
                        SET last_status = ?, last_checked = ?
                        WHERE id = ?
                        """,
                        (last_status, last_checked, row["id"]),
                    )

        db.commit()


def keep_alive_ping():
    """
    Ping the app's own URL every 14 minutes to prevent Render free-tier
    from spinning down the instance and stopping the scheduler.
    Requires RENDER_EXTERNAL_URL or APP_URL to be set in env vars.
    """
    if not RENDER_EXTERNAL_URL:
        return
    try:
        requests.get(f"{RENDER_EXTERNAL_URL}/", timeout=5)
        print(f"[KEEP-ALIVE] Pinged {RENDER_EXTERNAL_URL}/ successfully")
    except Exception as e:
        print(f"[KEEP-ALIVE] Ping failed: {e}")


scheduler.add_job(check_automations, "interval", minutes=1)
scheduler.add_job(keep_alive_ping, "interval", minutes=14)

with app.app_context():
    init_db()

# ---------- ROUTES ----------

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/chat")
def chat():
    first_question = request.args.get("q", "")
    return render_template("chat.html", first_question=first_question)


@app.route("/automation")
def automation_page():
    db = get_db()
    rows = db.execute(
        "SELECT * FROM automations ORDER BY id DESC"
    ).fetchall()
    return render_template("automation.html", automations=rows)

@app.route("/api/automation/create", methods=["POST"])
def api_create_automation():
    data = request.get_json() or {}
    instruction = (data.get("instruction") or "").strip()

    if not instruction:
        return jsonify({"success": False, "error": "instruction_required"}), 400

    # Optional overrides from user
    user_freq = data.get("frequency_minutes")
    try:
        if user_freq is not None:
            user_freq = int(user_freq)
            if user_freq < 1:
                user_freq = 1
    except (TypeError, ValueError):
        user_freq = None

    user_url = (data.get("target_url") or "").strip() or None
    extra_notes = (data.get("extra_notes") or "").strip() or None

    # Parse instruction (model can still propose its own frequency)
    parsed = parse_automation_instruction(instruction, user_freq=user_freq)

    site_domain = parsed.get("site_domain")
    topic = parsed.get("topic")

    resolved_url = resolve_initial_url(site_domain, topic)

    raw_url = parsed.get("url")
    if site_domain and site_domain.lower() == "upsc.gov.in":
        url = resolved_url
    else:
        url = raw_url or resolved_url

    # If user provided a URL explicitly, override everything
    if user_url:
        url = user_url

    main_keyword = parsed.get("main_keyword")
    backup_keywords = parsed.get("backup_keywords") or []
    freq = parsed.get("frequency_minutes", 15)

    # If user gave a frequency, override model suggestion
    if isinstance(user_freq, int):
        freq = user_freq

    print("NEW AUTOMATION PARSED:")
    print("  site_domain:", site_domain)
    print("  topic      :", topic)
    print("  url        :", url)
    print("  main_kw    :", main_keyword)
    print("  backups    :", backup_keywords)
    print("  freq       :", freq)
    print("  extra_notes:", extra_notes)

    keywords_payload = {
        "main_keyword": main_keyword,
        "backup_keywords": backup_keywords,
        "extra_notes": extra_notes,
    }
    keywords_json = json.dumps(keywords_payload, ensure_ascii=False)

    db = get_db()
    db.execute(
        """
        INSERT INTO automations
        (description, url, keyword, frequency_minutes, status, keywords_json)
        VALUES (?, ?, ?, ?, 'active', ?)
        """,
        (instruction, url, main_keyword, freq, keywords_json),
    )
    db.commit()

    return jsonify(
        {
            "success": True,
            "parsed": parsed,
        }
    )

# ---------- AUTOMATIONS API FOR TABLE ----------

@app.route("/api/automations", methods=["GET"])
def api_automations():
    db = get_db()
    rows = db.execute(
        """
        SELECT id, description, status, frequency_minutes,
               last_status, last_checked
        FROM automations
        ORDER BY id DESC
        """
    ).fetchall()

    items = []
    for r in rows:
        items.append(
            {
                "id": r["id"],
                "description": r["description"],
                "status": r["status"],
                "frequency_minutes": r["frequency_minutes"],
                "last_status": r["last_status"],
                "last_checked": r["last_checked"],
            }
        )
    return jsonify({"items": items})

# ---------- NOTIFICATIONS & DEBUG APIs ----------

@app.route("/api/notifications", methods=["GET"])
def api_notifications():
    db = get_db()
    rows = db.execute(
        """
        SELECT n.id, n.automation_id, n.message, n.created_at, n.is_read,
               a.description
        FROM notifications n
        LEFT JOIN automations a ON n.automation_id = a.id
        WHERE n.is_read = 0
        ORDER BY n.created_at DESC
        LIMIT 20
        """
    ).fetchall()
    return jsonify([dict(r) for r in rows])

@app.route("/api/automation/<int:auto_id>/details", methods=["GET"])
def api_automation_details(auto_id):
    db = get_db()
    row = db.execute(
        """
        SELECT id, description, url, keyword, frequency_minutes,
               status, last_status, last_checked, keywords_json
        FROM automations
        WHERE id = ?
        """,
        (auto_id,),
    ).fetchone()

    if row is None:
        return jsonify({"error": "not_found"}), 404

    return jsonify(
        {
            "id": row["id"],
            "description": row["description"],
            "url": row["url"],
            "keyword": row["keyword"],
            "frequency_minutes": row["frequency_minutes"],
            "status": row["status"],
            "last_status": row["last_status"],
            "last_checked": row["last_checked"],
            "keywords_json": row["keywords_json"],
        }
    )

@app.route("/api/health")
def api_health():
    """Diagnostic endpoint — check scheduler and env var status on Render."""
    import threading
    apscheduler_threads = [t.name for t in threading.enumerate() if "APScheduler" in t.name]
    return jsonify({
        "scheduler_running": scheduler.running,
        "apscheduler_threads": apscheduler_threads,
        "gemini_key_set": bool(GEMINI_API_KEY),
        "keep_alive_url": RENDER_EXTERNAL_URL,
        "db_path": DB_PATH,
        "pid": os.getpid(),
    })

@app.route("/api/notifications/mark-read", methods=["POST"])
def api_notifications_mark_read():
    db = get_db()
    db.execute("UPDATE notifications SET is_read = 1 WHERE is_read = 0")
    db.commit()
    return jsonify({"success": True})

# ---------- NEW: PAUSE/RESUME & DELETE APS ----------

@app.route("/api/automation/<int:auto_id>/toggle", methods=["POST"])
def api_automation_toggle(auto_id):
    """
    Toggle one automation between active and paused.
    Completed tasks stay completed and are not reactivated.
    """
    db = get_db()
    row = db.execute(
        "SELECT status FROM automations WHERE id = ?",
        (auto_id,),
    ).fetchone()
    if row is None:
        return jsonify({"error": "not_found"}), 404

    current = row["status"]

    if current == "completed":
        # Do not change completed tasks
        return jsonify(
            {
                "success": False,
                "status": current,
                "message": "completed task cannot be toggled",
            }
        ), 400

    new_status = "paused" if current == "active" else "active"

    db.execute(
        "UPDATE automations SET status = ? WHERE id = ?",
        (new_status, auto_id),
    )
    db.commit()
    return jsonify({"success": True, "status": new_status})

@app.route("/api/automation/<int:auto_id>", methods=["DELETE"])
def api_automation_delete(auto_id):
    """
    Delete one automation and its notifications.
    """
    db = get_db()
    db.execute("DELETE FROM notifications WHERE automation_id = ?", (auto_id,))
    db.execute("DELETE FROM automations WHERE id = ?", (auto_id,))
    db.commit()
    return jsonify({"success": True})

# ---------- CHAT API (for chat.html) ----------

@app.route("/api/chat", methods=["POST"])
def api_chat():
    data = request.get_json() or {}
    message = (data.get("message") or "").strip()
    
    if not message:
        return jsonify({"error": "No message provided"}), 400
    
    try:
        resp = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=message,
            config={"temperature": 0.7},
        )
        reply = resp.text.strip()
        return jsonify({"reply": reply}), 200
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/new_chat", methods=["POST"])
def api_new_chat():
    # Clear conversation (placeholder for now - you can add session management later)
    return jsonify({"success": True}), 200




# ---------- MAIN ----------

if __name__ == "__main__":
    print("Project-V started.")
    app.run(debug=True)
# -----------------------

@app.route('/status')
@app.route('/docs')
@app.route('/support')
@app.route('/pricing')
@app.route('/changelog')
@app.route('/examples')
@app.route('/contact')
@app.route('/privacy')
@app.route('/terms')
def coming_soon():
    return render_template('coming_soon.html')


