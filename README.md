# Project V - Natural-Language Web Monitoring Agent

**Tell it what you're waiting for in plain English. Project V works out where to look, watches the page on a schedule, and notifies you the moment it happens.**

> *"Notify me when UPSC releases the Civil Services interview schedule."*
>
> Project V turns that sentence into a structured monitoring job: target website, page URL, primary keyword, fallback keywords and check frequency. It then polls the page in the background and fires a browser notification when the event appears.

No CSS selectors, no cron syntax, no scraping code. The LLM handles intent understanding; a deterministic engine handles checking, matching and alerting.

---

## The problem

Important public announcements (exam results, interview schedules, admit cards, ticket releases, product launches) appear on websites with no reliable alert system. People end up refreshing the same pages for days. Existing page-change monitors require the user to pick exact URLs and CSS elements, and fire on *any* change, which creates noise.

Project V lets users describe the **event** they care about instead of the **page element**, and only alerts when that event is detected.

## Key features

- **Natural-language task creation** - Gemini 2.5 Flash parses a free-text instruction into strict JSON (`site_domain`, `url`, `main_keyword`, `backup_keywords`, `frequency_minutes`) at low temperature for consistent output.
- **Self-healing URL resolution** - if no reliable page URL is known, the agent asks the LLM for the most specific official page at check time, validates it, stores it and retries on the next cycle if it fails.
- **Two-stage keyword matching** - an exact phrase match first, then a fuzzy token-overlap matcher with stop-word removal, intent-word boosting (e.g. "result", "released", "admit card") and year-aware rules to catch announcements that are worded differently from the user's request.
- **Background scheduling with per-task frequency** - APScheduler runs a one-minute heartbeat; each automation is checked only when its own interval is due.
- **Resilient fetching and clear status** - retries on network errors and distinguishes `not_found`, `http_403` (site blocks bots), `http_5xx` and network errors, so the user knows *why* a check failed.
- **Real-time notifications** - in-app notification centre with unread state, plus native desktop notifications through the browser.
- **Full task lifecycle** - create, pause/resume, inspect (debug view), delete; tasks auto-complete after they trigger so users are never spammed.
- **Built-in AI chat** - a general Gemini-powered assistant alongside the automation dashboard.
- **Production deployment** - served by Gunicorn on Render, with a fix for a subtle multi-process bug (below) and a keep-alive job for free-tier hosting.

## Architecture

```
                 ┌────────────────────────────────────────────┐
  Browser UI ───►│ Flask app (REST API + Jinja templates)     │
  (dashboard,    │                                            │
   chat, bell)   │  POST /api/automation/create               │
        ▲        │     └─► Gemini: instruction -> JSON spec   │
        │        │            └─► SQLite: automations table   │
        │        │                                            │
        │        │  APScheduler (1-min heartbeat)             │
        │        │     └─► due tasks only (per-task freq)     │
        │        │          ├─► resolve URL (Gemini, if none) │
        │        │          ├─► HTTP fetch with retry         │
        │        │          ├─► exact + fuzzy keyword match   │
        │        │          └─► on match: notification row,   │
        │        │                       task -> completed    │
        └────────┤  GET /api/notifications (polled by UI)     │
                 └────────────────────────────────────────────┘
```

## Engineering highlights

**Scheduler threads vs. Gunicorn forking.** In production, automations silently never fired. The cause: APScheduler's `BackgroundScheduler` runs in a thread, and `os.fork()` does not copy threads. Gunicorn's worker processes therefore inherited a scheduler object that *reported* `running = True` while its thread was gone. The fix (`gunicorn.conf.py`) uses a `post_fork` hook to shut down the dead scheduler and restart it inside each worker.

**LLM output you can trust.** The LLM is used only where language understanding is needed (parsing intent, picking a URL). Its output is constrained to a fixed JSON schema, cleaned of markdown fences, type-checked, and backed by safe defaults if parsing fails, so a bad model response never crashes the pipeline.

**Precision over noise.** Instead of alerting on any page change, the matcher requires a meaningful overlap with the user's event, weighted toward intent words and years, and each task stops after one confirmed trigger.

## Tech stack

| Layer | Technology |
|---|---|
| Backend | Python 3.12, Flask |
| AI | Google Gemini 2.5 Flash (`google-genai` SDK) |
| Scheduling | APScheduler |
| Storage | SQLite |
| Frontend | Jinja2 templates, vanilla JavaScript, Web Notifications API |
| Deployment | Gunicorn on Render |

## API

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/api/automation/create` | Create a task from a natural-language instruction (optional overrides: `frequency_minutes`, `target_url`, `keyword`) |
| GET | `/api/automations` | List tasks with status and last check result |
| GET | `/api/automation/<id>/details` | Full details of one task |
| POST | `/api/automation/<id>/toggle` | Pause or resume a task |
| DELETE | `/api/automation/<id>` | Delete a task |
| GET | `/api/notifications` | List notifications |
| POST | `/api/notifications/mark-read` | Mark all notifications as read |
| POST | `/api/chat` | Chat with the Gemini assistant |
| GET | `/api/health` | Health check |

## Run locally

```bash
git clone https://github.com/TPVardhan/Project-V.git
cd Project-V
python -m venv venv && source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                               # then add your GEMINI_API_KEY
python app.py
```

Open http://127.0.0.1:5000. The SQLite database is created automatically on first run.

## Deploy on Render

1. Create a new **Web Service** from this repository.
2. Build command: `pip install -r requirements.txt`
3. Start command: taken from the `Procfile` (`gunicorn app:app --config gunicorn.conf.py`).
4. Add environment variables `GEMINI_API_KEY` and `FLASK_SECRET_KEY`.

## Known limitations and roadmap

- Pages rendered by JavaScript or protected by bot detection return little or no usable HTML; a headless-browser fetcher (Playwright) would cover these.
- SQLite on free hosting is not persistent across redeploys; moving to PostgreSQL is the next step for multi-user use.
- Notifications are in-app and browser-based; email, Telegram and WhatsApp delivery are planned.
- Single-user today; authentication and per-user task lists are on the roadmap.
