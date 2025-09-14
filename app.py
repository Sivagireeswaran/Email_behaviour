"""
Email Behavior Orchestrator

Features:
- behavior->action rules
- Thread card UI with pills, expanders, and per-thread Analyze
- Search & filter
- run_agents() that uses cached LLM wrapper (cached_analyze)
- Per-thread AI Summary, Detected Behaviors, Suggested Actions
- Approve/Override workflow, decisions auditing & downloads
- Batch analyze, parallelize, atomic save, ai_history
- Flexible secrets lookup, robust parsing
- Local persistence: email_threads.json (seed), results.json, decisions.json
- Sidebar logo (logo.jpeg)
"""

import streamlit as st
import os
import json
import requests
import tempfile
import concurrent.futures
import re
from datetime import datetime
from typing import List, Dict, Any

# -------------------------------
# Constants & Defaults
# -------------------------------
DATA_FILE = "email_threads.json"
RESULTS_FILE = "results.json"
DECISIONS_FILE = "decisions.json"

DEFAULT_RULES = {
    "Confirmation": "Close thread",
    "Objection": "Escalate to Sales",
    "Escalation": "Forward to Manager",
    "New Information": "Update CRM",
    "New Info": "Update CRM",  # Support both variations
    "Unknown": "Manual Review",
}

# -------------------------------
# Utility: safe parse for LLM responses
# -------------------------------
def safe_parse_choice_content(content: str) -> Dict[str, Any]:
    """Attempt several strategies to parse a JSON-like response from model."""
    try:
        return json.loads(content)
    except Exception:
        # Try to extract a JSON object by naive brace matching
        start = content.find("{")
        end = content.rfind("}")
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(content[start:end + 1])
            except Exception:
                pass
    return {"behavior": "Unknown", "proposed_action": "Manual Review", "raw": content}


# -------------------------------
# Persistence (load/save JSON) with atomic save
# -------------------------------
def atomic_save(path: str, data: Any):
    tmp = None
    try:
        fd, tmp = tempfile.mkstemp(prefix="tmp_", suffix=".json", dir=".")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp, path)
    except Exception as e:
        st.error(f"Failed to save {path}: {e}")
        if tmp and os.path.exists(tmp):
            os.remove(tmp)


def load_json(path: str, default: Any):
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return default
    return default


# Seed threads (if no data file)
def seed_threads() -> List[Dict[str, Any]]:
    return [
        {
            "thread_id": "T001",
            "hotel": "Hotel Plaza",
            "subject": "Booking confirmation",
            "emails": [
                {"from": "you", "text": "Hello, can you confirm your booking?", "timestamp": "2025-01-01T10:00:00Z"},
                {"from": "hotel", "text": "Yes, we’d like to confirm our booking.", "timestamp": "2025-01-01T10:02:00Z"},
            ],
            "ai_detected": None,
            "ai_action": None,
            "human_final_action": None,
            "status": "Pending",
            "ai_history": [],
        },
        {
            "thread_id": "T002",
            "hotel": "Sunrise Inn",
            "subject": "Proposal follow-up",
            "emails": [
                {"from": "you", "text": "Please review the proposal.", "timestamp": "2025-01-03T08:00:00Z"},
                {"from": "hotel", "text": "We cannot proceed until pricing is clarified.", "timestamp": "2025-01-03T08:10:00Z"},
            ],
            "ai_detected": None,
            "ai_action": None,
            "human_final_action": None,
            "status": "Pending",
            "ai_history": [],
        },
    ]


def load_threads() -> List[Dict[str, Any]]:
    # First try to load from the main data file (where analysis results are saved)
    main_data = load_json(DATA_FILE, [])
    if main_data:
        return main_data
    # If no main data file exists, load from sample data
    sample_data = load_json("data/threads.sample.json", [])
    if sample_data:
        return sample_data
    # Fallback to seed data
    return seed_threads()


def save_threads(threads: List[Dict[str, Any]]):
    atomic_save(DATA_FILE, threads)


def load_results() -> Dict[str, Any]:
    return load_json(RESULTS_FILE, {})


def save_results(results: Dict[str, Any]):
    atomic_save(RESULTS_FILE, results)


def load_decisions() -> List[Dict[str, Any]]:
    return load_json(DECISIONS_FILE, [])


def append_decision(decision: Dict[str, Any]):
    decisions = load_decisions()
    decisions.append(decision)
    atomic_save(DECISIONS_FILE, decisions)


# -------------------------------
# LLM API integration (flexible secrets lookup)
# -------------------------------
def get_secret(key: str):
    # support both flat and nested [api] style secrets
    try:
        # First try direct access
        if key in st.secrets:
            return st.secrets.get(key)
        
        # Try nested [api] section
        if "api" in st.secrets:
            api_section = st.secrets.get("api", {})
            if isinstance(api_section, dict):
                # Try both original case and lowercase
                if key in api_section:
                    return api_section.get(key)
                if key.lower() in api_section:
                    return api_section.get(key.lower())
        
        return None
    except Exception as e:
        print(f"Error getting secret {key}: {e}")
        return None


# Debug: Print available secrets
try:
    print("Available secrets:", list(st.secrets.keys()))
    if "api" in st.secrets:
        print("API section:", st.secrets.get("api"))
except Exception as e:
    print("Error accessing secrets:", e)

API_URL = get_secret("API_URL") or get_secret("api_url")
API_KEY = get_secret("API_KEY") or get_secret("api_key")
MODEL_NAME = get_secret("MODEL_NAME") or "llama3-70b-8192"



def analyze_email_with_groq_raw(email_text: str) -> Dict[str, Any]:
    """Call the LLM and return raw content or error dict."""
    if not API_KEY or not API_URL:
        return {"behavior": "Unknown", "proposed_action": "Manual Review", "error": "Missing API config"}

    prompt = f"""
You are an assistant helping an email operations team.

Task: Read the email reply and classify the hotel's response.
Always classify into exactly one of these behaviors:
- Confirmation
- Objection
- Escalation
- New Information
- Unknown

Then return the mapped action according to fixed rules:
Confirmation -> Close thread
Objection -> Escalate to Sales
Escalation -> Forward to Manager
New Information -> Update CRM
Unknown -> Manual Review

Email to analyze:
\"\"\"{email_text}\"\"\"

Respond ONLY in valid JSON like:
{{
  "behavior": "Objection",
  "proposed_action": "Escalate to Sales"
}}
"""

    headers = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}
    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": "You are a precise email classification assistant."},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
    }

    try:
        resp = requests.post(API_URL, headers=headers, json=payload, timeout=30)
        resp.raise_for_status()
        body = resp.json()
        content = None
        if isinstance(body, dict):
            choices = body.get("choices")
            if choices and isinstance(choices, list):
                # typical: choices[0].message.content
                content = choices[0].get("message", {}).get("content") if isinstance(choices[0].get("message"), dict) else choices[0].get("text")
            elif "text" in body:
                content = body.get("text")
            elif "message" in body:
                content = body.get("message")
        if content is None:
            content = json.dumps(body)
        return {"raw_content": content}
    except Exception as e:
        # Return more detailed error information
        return {
            "behavior": "Unknown", 
            "proposed_action": "Manual Review", 
            "error": str(e),
            "api_url": API_URL,
            "model": MODEL_NAME,
            "has_api_key": bool(API_KEY)
        }


@st.cache_data(ttl=3600)
def cached_analyze(email_text: str) -> Dict[str, Any]:
    """Cached wrapper around analyze call; returns parsed result with raw output."""
    raw = analyze_email_with_groq_raw(email_text)
    if "raw_content" in raw:
        parsed = safe_parse_choice_content(raw["raw_content"])
        parsed["raw_model_output"] = raw["raw_content"]
        return parsed
    return raw


# -------------------------------
# Heuristic analysis functions (fallback when API is not available)
# -------------------------------
def _heuristic_behavior_detection(messages: List[Dict[str, Any]]) -> List[str]:
    """Detect behaviors using pattern matching on email text."""
    text = "\n".join((m.get("text") or "").lower() for m in messages)
    behaviors = []
    
    # Confirmation patterns - more comprehensive
    if re.search(r"\b(received|interested|confirmed|sounds good|ok|okay|proceed|yes|agree|accept|approve|welcome|thank you|appreciate|look forward|excited|pleased)\b", text):
        behaviors.append("Confirmation")
    
    # Objection patterns
    if re.search(r"\b(don't|cannot|can't|no |not do|fully booked|unavailable|decline|reject|not interested|not possible|unable)\b", text):
        behaviors.append("Objection")
    
    # Escalation patterns
    if re.search(r"\b(contact|sales director|manager|escalate|escalation|forward|supervisor|lead|head|boss)\b", text):
        behaviors.append("Escalation")
    
    # New Information patterns - more comprehensive
    if re.search(r"\b(details|jane|info|information|update|note|fyi|proposal|timeline|schedule|deadline|requirements|specifications|document|attachment)\b", text):
        behaviors.append("New Information")
    
    if not behaviors:
        behaviors.append("Uncategorized")
    
    # de-dup while preserving order
    seen = set()
    uniq = []
    for b in behaviors:
        if b not in seen:
            seen.add(b)
            uniq.append(b)
    return uniq


def _heuristic_summary(messages: List[Dict[str, Any]]) -> str:
    """Generate a simple summary from email messages."""
    if not messages:
        return ""
    last = messages[-1]
    opener = messages[0]
    return (
        f"Outreach sent: '{(opener.get('text') or '')[:80]}'. "
        f"Latest reply from {last.get('from')}: '{(last.get('text') or '')[:120]}'."
    )


# -------------------------------
# run_agents() - single place to convert LLM output into AI "result" shape
# -------------------------------
def run_agents(thread: Dict[str, Any]) -> Dict[str, Any]:
    """
    Given a thread, analyze the last hotel reply and return an ai_out dict:
    {
      "summary": "...",
      "behaviors": [...],
      "suggested_actions": [...],
      "raw": ...
    }
    """
    # Handle both "emails" and "messages" data structures
    messages = thread.get("emails", []) or thread.get("messages", [])
    
    last_msg = next((m for m in reversed(messages) if m.get("from") == "hotel"), None)
    if not last_msg:
        # fallback to last message overall
        last_msg = messages[-1] if messages else {"text": ""}

    text = last_msg.get("text", "")
    
    # Check if API is configured
    if not API_KEY or not API_URL:
        # Use heuristic fallback when API is not configured
        behaviors = _heuristic_behavior_detection(messages)
        summary = _heuristic_summary(messages)
        behavior = behaviors[0] if behaviors else "Unknown"
        proposed = DEFAULT_RULES.get(behavior, "Manual Review")
        
        ai_out = {
            "summary": summary,
            "behaviors": behaviors,
            "suggested_actions": [proposed],
            "raw": {"error": "API not configured, using heuristic analysis", "api_key": bool(API_KEY), "api_url": bool(API_URL)},
        }
        return ai_out
    
    # If API is configured, use it
    try:
        parsed = cached_analyze(text)
        behavior = parsed.get("behavior", "Unknown")
        proposed = parsed.get("proposed_action") or DEFAULT_RULES.get(behavior, "Manual Review")
        summary = parsed.get("summary") or (text[:200] + ("..." if len(text) > 200 else ""))

        ai_out = {
            "summary": summary,
            "behaviors": [behavior] if behavior else [],
            "suggested_actions": [proposed],
            "raw": parsed.get("raw_model_output") or parsed,
        }
        return ai_out
    except Exception as e:
        # Fallback to heuristic if API fails
        behaviors = _heuristic_behavior_detection(messages)
        summary = _heuristic_summary(messages)
        behavior = behaviors[0] if behaviors else "Unknown"
        proposed = DEFAULT_RULES.get(behavior, "Manual Review")
        
        ai_out = {
            "summary": summary,
            "behaviors": behaviors,
            "suggested_actions": [proposed],
            "raw": {"error": f"API failed, using heuristic analysis: {str(e)}"},
        }
        return ai_out


# -------------------------------
# UI Helpers: tags, pills, layout CSS
# -------------------------------
def _tag(color: str, text: str):
    st.markdown(
        f"<span style='background:{color};color:white;padding:4px 10px;border-radius:12px;font-size:12px;margin-right:6px'>{text}</span>",
        unsafe_allow_html=True,
    )


def _pill(text: str):
    st.markdown(
        f"<span style='border:1px solid #ddd;padding:4px 10px;border-radius:12px;font-size:12px;margin-right:6px'>{text}</span>",
        unsafe_allow_html=True,
    )


CARD_CSS = """
<style>
.card {
  border: 1px solid #e6e9ee;
  padding: 12px;
  border-radius: 10px;
  margin-bottom: 12px;
  background: white;
  box-shadow: 0 1px 3px rgba(18, 24, 32, 0.04);
}
.small-muted { color: #6b7280; font-size:12px; }
</style>
"""

# -------------------------------
# App UI
# -------------------------------
st.set_page_config(page_title="Email Behavior Orchestrator", layout="wide")
st.markdown(CARD_CSS, unsafe_allow_html=True)

# Sidebar logo (local)
if os.path.exists("logo.jpeg"):
    st.sidebar.image("logo.jpeg", width=140)
else:
    st.sidebar.write("")  # placeholder

# Sidebar fixed rules (read-only)
st.sidebar.header("⚙️ Behavior → Action Rules (Fixed)")
for k, v in DEFAULT_RULES.items():
    st.sidebar.markdown(f"**{k} → {v}**")
st.sidebar.markdown("---")

# Controls: batch analyze & parallelism
st.sidebar.markdown("### Batch & Settings")
max_workers = st.sidebar.slider("Parallel workers", 1, 8, 4)
if st.sidebar.button("🔎 Analyze pending threads (batch)"):
    threads = load_threads()
    pending = [t for t in threads if not t.get("ai_detected") or t.get("ai_detected") == "Unknown"]
    if not pending:
        st.sidebar.info("No pending threads.")
    else:
        # Create progress tracking
        progress_bar = st.sidebar.progress(0)
        status_text = st.sidebar.empty()
        
        with st.spinner(f"🤖 Analyzing {len(pending)} threads..."):
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
                fut_to_thread = {ex.submit(run_agents, t): t for t in pending}
                completed = 0
                total = len(pending)
                
                for fut in concurrent.futures.as_completed(fut_to_thread):
                    t = fut_to_thread[fut]
                    try:
                        ai_out = fut.result()
                        # map first behavior to ai_detected
                        beh = ai_out.get("behaviors", [None])[0] or "Unknown"
                        act = ai_out.get("suggested_actions", [DEFAULT_RULES.get(beh, "Manual Review")])[0]
                        t["ai_detected"] = beh
                        t["ai_action"] = act
                        # Get the last email text safely
                        last_email_text = ""
                        messages = t.get("emails", []) or t.get("messages", [])
                        if messages:
                            last_email_text = messages[-1].get("text", "")
                        
                        t.setdefault("ai_history", []).append({
                            "ts": datetime.utcnow().isoformat() + "Z",
                            "email": last_email_text,
                            "behavior": beh,
                            "proposed_action": act,
                            "raw": ai_out.get("raw"),
                        })
                    except Exception as e:
                        t["ai_detected"] = "Unknown"
                        t["ai_action"] = "Manual Review"
                        # Get the last email text safely
                        last_email_text = ""
                        messages = t.get("emails", []) or t.get("messages", [])
                        if messages:
                            last_email_text = messages[-1].get("text", "")
                        
                        t.setdefault("ai_history", []).append({
                            "ts": datetime.utcnow().isoformat() + "Z",
                            "email": last_email_text,
                            "behavior": "Unknown",
                            "proposed_action": "Manual Review",
                            "error": str(e),
                        })
                    
                    # Update progress
                    completed += 1
                    progress = completed / total
                    progress_bar.progress(progress)
                    status_text.text(f"📊 Processed {completed}/{total} threads...")
            
            # Final status
            progress_bar.progress(1.0)
            status_text.text("💾 Saving results...")
            save_threads(threads)
            status_text.text("✅ Batch analysis complete!")
            
            # Show summary
            analyzed_count = len([t for t in threads if t.get("ai_detected") and t.get("ai_detected") != "Unknown"])
            st.sidebar.success(f"🎉 Batch analysis complete! Analyzed {analyzed_count} threads ✅")

st.sidebar.markdown("---")
st.sidebar.markdown("Data files saved locally: `email_threads.json`, `results.json`, `decisions.json`")

# Main header
col_left, col_right = st.columns([0.7, 0.3])
with col_left:
    st.title("📩 Email Behavior Orchestrator")
    st.write("AI suggests actions — humans decide. Use per-thread Analyze, then Approve or Override.")
with col_right:
    st.markdown("### Quick actions")
    if st.button("Export results.json"):
        st.download_button("Download results.json", json.dumps(load_results(), indent=2), file_name="results.json")
    if st.button("Export decisions.json"):
        st.download_button("Download decisions.json", json.dumps(load_decisions(), indent=2), file_name="decisions.json")

st.markdown("---")

# Search & Filters
q = st.text_input("Search subject or hotel", key="search_q")
beh_filter = st.multiselect("Filter by detected behavior", options=list(DEFAULT_RULES.keys()), key="beh_filter")

# Load data
threads = load_threads()
results = load_results()  # we will keep supplemental results here if needed

# Helper: render single thread card (improved UI)
def thread_card(thread: Dict[str, Any]):
    tid = thread.get("thread_id") or thread.get("id") or "unknown"
    # card container
    st.markdown(f"<div class='card' id='card_{tid}'>", unsafe_allow_html=True)
    top_cols = st.columns([0.7, 0.12, 0.18])
    with top_cols[0]:
        # Add analysis status indicator
        ai_detected = thread.get("ai_detected")
        if ai_detected and ai_detected != "Unknown":
            status_icon = "🤖"
            status_color = "#28a745"  # Green
        else:
            status_icon = "⏳"
            status_color = "#6c757d"  # Gray
        
        st.subheader(f"{status_icon} {thread.get('subject', f'Thread {tid}')}")
        st.markdown(f"<div class='small-muted'>Hotel: <b>{thread.get('hotel', 'Unknown')}</b></div>", unsafe_allow_html=True)
        # Handle both "emails" and "messages" data structures
        messages = thread.get('emails', []) or thread.get('messages', [])
        status_text = f"Messages: {len(messages)} • Status: {thread.get('status', 'Pending')}"
        if ai_detected and ai_detected != "Unknown":
            status_text += f" • AI: {ai_detected}"
        st.caption(status_text)
    with top_cols[1]:
        # analyze per-thread
        if st.button("🔍 Analyze", key=f"analyze_{tid}"):
            # Show loading indicator
            with st.spinner("🤖 AI is analyzing the email thread..."):
                # Add progress steps
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                # Step 1: Preparing analysis
                progress_bar.progress(25)
                status_text.text("📝 Preparing email content for analysis...")
                
                # Step 2: Running analysis
                progress_bar.progress(50)
                status_text.text("🧠 Running AI analysis...")
                
                # run agents synchronously for this thread (small scale)
                ai_out = run_agents(thread)
                
                # Step 3: Processing results
                progress_bar.progress(75)
                status_text.text("⚙️ Processing analysis results...")
                
                behavior = ai_out.get("behaviors", ["Unknown"])[0] if ai_out.get("behaviors") else "Unknown"
                action = ai_out.get("suggested_actions", [DEFAULT_RULES.get(behavior, "Manual Review")])[0]
                thread["ai_detected"] = behavior
                thread["ai_action"] = action
                
                # Get the last email text safely
                last_email_text = ""
                messages = thread.get("emails", []) or thread.get("messages", [])
                if messages:
                    last_email_text = messages[-1].get("text", "")
                
                thread.setdefault("ai_history", []).append({
                    "ts": datetime.utcnow().isoformat() + "Z",
                    "email": last_email_text,
                    "behavior": behavior,
                    "proposed_action": action,
                    "raw": ai_out.get("raw"),
                })
                
                # Step 4: Saving results
                progress_bar.progress(90)
                status_text.text("💾 Saving analysis results...")
                
                save_threads(threads)
                # also save to results.json for visibility
                results[tid] = {"ai": ai_out, "decision": None, "decided_at": None}
                save_results(results)
                
                # Complete
                progress_bar.progress(100)
                status_text.text("✅ Analysis complete!")
                
                # Small delay to show completion
                import time
                time.sleep(0.5)
                
            st.rerun()
    with top_cols[2]:
        # quick approve if already analyzed
        if thread.get("ai_action"):
            if st.button("Quick Approve", key=f"quick_{tid}"):
                thread["human_final_action"] = thread["ai_action"]
                thread["status"] = "Approved"
                thread.setdefault("ai_history", []).append({
                    "ts": datetime.utcnow().isoformat() + "Z",
                    "note": "Quick approve",
                    "final_action": thread["human_final_action"]
                })
                save_threads(threads)
                st.rerun()

    # view messages
    st.markdown("<hr />", unsafe_allow_html=True)
    with st.expander("View Thread Messages", expanded=False):
        # Handle both "emails" and "messages" data structures
        messages = thread.get("emails", []) or thread.get("messages", [])
        for msg in messages:
            bg = "#f7faff" if msg.get("from") == "hotel" else "#f8f9fa"
            st.markdown(
                f"<div style='background:{bg};padding:10px;border-radius:8px;margin-bottom:6px'>"
                f"<b>{msg.get('from').title()}</b> • <i>{msg.get('timestamp','')}</i><br>"
                f"{msg.get('text')}</div>",
                unsafe_allow_html=True,
            )

    # AI suggestion block
    st.markdown("### 🤖 AI Suggestion")
    ai_detected = thread.get("ai_detected") or "(not analyzed)"
    ai_action = thread.get("ai_action") or "(not analyzed)"
    st.write(f"**Behavior Detected:** {ai_detected}")
    st.write(f"**Proposed Action:** {ai_action}")

    # AI history & raw
    st.markdown("### 📝 AI Audit History")
    if thread.get("ai_history"):
        for h in thread["ai_history"][::-1]:
            st.write(f"- {h.get('ts')}: {h.get('behavior')} → {h.get('proposed_action')}")
            if st.checkbox(f"Show raw (thread {tid}, {h.get('ts')})", key=f"raw_{tid}_{h.get('ts')}"):
                st.code(h.get("raw") or h)
    else:
        st.info("No AI history for this thread yet. Run Analyze.")

    st.markdown("---")
    # Approve / Override form
    with st.form(key=f"actions_form_{tid}"):
        colA, colB = st.columns([0.6, 0.4])
        with colA:
            default_action = thread.get("human_final_action") or (ai_action if ai_action != "(not analyzed)" else "")
            chosen = st.text_area("Final action(s)", value=default_action, key=f"final_{tid}", height=90)
        with colB:
            approve = st.form_submit_button("✅ Approve")
            override = st.form_submit_button("✏️ Override")
        if approve:
            # save approve
            thread["human_final_action"] = chosen
            thread["status"] = "Approved"
            thread.setdefault("ai_history", []).append({
                "ts": datetime.utcnow().isoformat() + "Z",
                "note": "Human approved",
                "final_action": chosen
            })
            save_threads(threads)
            append_decision({
                "thread_id": tid,
                "approved": True,
                "action": chosen,
                "behaviors": [thread.get("ai_detected")] if thread.get("ai_detected") else [],
                "summary": (thread.get("emails")[-1]["text"][:200] if thread.get("emails") else ""),
                "decided_at": datetime.utcnow().isoformat() + "Z",
            })
            results[tid] = {"ai": {"behaviors": [thread.get("ai_detected")]}, "decision": {"action": chosen, "approved": True}, "decided_at": datetime.utcnow().isoformat() + "Z"}
            save_results(results)
            st.success("Approved and saved ✅")
        if override:
            thread["human_final_action"] = chosen
            thread["status"] = "Approved"
            thread.setdefault("ai_history", []).append({
                "ts": datetime.utcnow().isoformat() + "Z",
                "note": "Human override",
                "final_action": chosen
            })
            save_threads(threads)
            append_decision({
                "thread_id": tid,
                "approved": False,
                "action": chosen,
                "behaviors": [thread.get("ai_detected")] if thread.get("ai_detected") else [],
                "summary": (thread.get("emails")[-1]["text"][:200] if thread.get("emails") else ""),
                "decided_at": datetime.utcnow().isoformat() + "Z",
            })
            results[tid] = {"ai": {"behaviors": [thread.get("ai_detected")]}, "decision": {"action": chosen, "approved": False}, "decided_at": datetime.utcnow().isoformat() + "Z"}
            save_results(results)
            st.warning("Override saved ⚠️")

    st.markdown("</div>", unsafe_allow_html=True)  # close card


# Filtering
filtered = []
q_lower = q.lower().strip()
beh_filter_set = set(beh_filter)
for t in threads:
    if q_lower:
        if q_lower not in (t.get("subject") or "").lower() and q_lower not in (t.get("hotel") or "").lower():
            continue
    if beh_filter_set:
        if not t.get("ai_detected") or t.get("ai_detected") not in beh_filter_set:
            continue
    filtered.append(t)

if not filtered:
    st.info("No threads match. Try clearing filters or run Analyze on threads.")
else:
    for t in filtered:
        thread_card(t)

# Decisions / results area
st.markdown("---")
st.subheader("Saved Decisions & Results")
results = load_results()
decisions = load_decisions()

if results:
    # build table view
    rows = []
    threads_map = {th.get("thread_id") or th.get("id"): th for th in threads}
    for tid, payload in results.items():
        t = threads_map.get(tid, {})
        ai = payload.get("ai", {})
        decision = payload.get("decision") or {}
        rows.append({
             "thread_id": tid,
            "subject": t.get("subject", ""),
            "hotel": t.get("hotel", ""),
            "behaviors": ", ".join(ai.get("behaviors", [])),
            "action": (decision or {}).get("action", ""),
            "approved": bool((decision or {}).get("approved")) if (decision and decision.get("approved") is not None) else False,
            "decided_at": payload.get("decided_at", ""),
        })
    st.dataframe(rows, width="stretch", hide_index=True)
    st.download_button("Download results.json", data=json.dumps(results, indent=2).encode("utf-8"), file_name="results.json", mime="application/json")
else:
    st.info("No results yet. Run Analyze per thread or batch analyze.")

if decisions:
    st.download_button("Download decisions.json", data=json.dumps(decisions, indent=2).encode("utf-8"), file_name="decisions.json", mime="application/json")

st.caption("Notes: Rules are fixed. Use per-thread Analyze to let the AI propose actions; then Approve or Override to save decisions.")
