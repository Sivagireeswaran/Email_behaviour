import os
import re
from typing import Any, Dict, List

# Import CrewAI lazily inside function to allow fallback if unavailable


SYSTEM_ANALYZER = (
    "You analyze hotel email threads. Identify behaviors among: "
    "Confirmation, Objection, Escalation, New Information, Uncategorized. "
    "Return a concise summary and a JSON array of behaviors."
)

SYSTEM_REVIEWER = (
    "You review the analyzer's output for correctness and completeness. "
    "If any behavior is missing or misclassified, return corrected behaviors and an improved summary."
)


def _compose_thread_text(thread: Dict[str, Any]) -> str:
    lines = [f"Subject: {thread.get('subject','')}", f"Hotel: {thread.get('hotel','')}"]
    for m in thread.get("messages", []):
        lines.append(f"[{m.get('timestamp')}] {m.get('from').title()}: {m.get('text')}")
    return "\n".join(lines)


def _heuristic_behavior_detection(messages: List[Dict[str, Any]]) -> List[str]:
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
    if not messages:
        return ""
    last = messages[-1]
    opener = messages[0]
    return (
        f"Outreach sent: '{(opener.get('text') or '')[:80]}'. "
        f"Latest reply from {last.get('from')}: '{(last.get('text') or '')[:120]}'."
    )


def run_agents(thread: Dict[str, Any]) -> Dict[str, Any]:
    # Model selection priority: MODEL_NAME > OPENAI_MODEL_NAME; if PPLX_API_KEY is set and no model chosen, use Perplexity model.
    model = os.environ.get("MODEL_NAME") or os.environ.get("OPENAI_MODEL_NAME")
    if not model:
        if os.environ.get("PPLX_API_KEY"):
            # Perplexity via LiteLLM routing in CrewAI
            model = "perplexity/llama-3.1-sonar-small-128k-chat"
        else:
            model = "gpt-4o-mini"
    try:
        from crewai import Agent, Task, Crew, Process

        analyzer = Agent(
            role="Email Behavior Analyzer",
            goal="Classify behaviors and summarize thread",
            backstory="Expert in reading hospitality email exchanges",
            llm=model,
            verbose=False,
        )

        reviewer = Agent(
            role="Output Reviewer",
            goal="Validate and correct analyzer output",
            backstory="Quality control specialist",
            llm=model,
            verbose=False,
        )

        text = _compose_thread_text(thread)

        analyze_task = Task(
            description=(
                "Given the following email thread, provide:\n"
                "1) A 3-5 sentence summary.\n"
                "2) A JSON object with key 'behaviors' as a unique array of labels among: "
                "['Confirmation','Objection','Escalation','New Information','Uncategorized'].\n"
                "Only include labels that actually appear.\n\n"
                f"THREAD:\n{text}"
            ),
            expected_output=(
                "A JSON with fields: summary (string), behaviors (string array)."
            ),
            agent=analyzer,
        )

        review_task = Task(
            description=(
                "Review the analyzer's JSON. If it's correct, repeat it unchanged. "
                "If incorrect, return corrected 'summary' and 'behaviors'."
            ),
            expected_output="A JSON with fields: summary, behaviors",
            agent=reviewer,
            context=[analyze_task],
        )

        crew = Crew(
            agents=[analyzer, reviewer],
            tasks=[analyze_task, review_task],
            process=Process.sequential,
            verbose=False,
        )

        result = crew.kickoff()

        # CrewAI may return a string or structured object; normalize
        import json

        def _parse_json(s: Any) -> Dict[str, Any]:
            if isinstance(s, dict):
                return s
            if isinstance(s, str):
                try:
                    return json.loads(s)
                except Exception:
                    # Try to find a JSON object in the string
                    start = s.find("{")
                    end = s.rfind("}")
                    if start != -1 and end != -1 and end > start:
                        try:
                            return json.loads(s[start : end + 1])
                        except Exception:
                            pass
            return {"summary": "", "behaviors": []}

        parsed = _parse_json(result)
        if "behaviors" in parsed and isinstance(parsed["behaviors"], list):
            parsed["behaviors"] = list(dict.fromkeys([str(b) for b in parsed["behaviors"]]))
        else:
            parsed["behaviors"] = []

        return {"summary": parsed.get("summary", ""), "behaviors": parsed.get("behaviors", [])}
    except Exception:
        # Fallback heuristic when CrewAI or OpenAI is unavailable
        msgs = thread.get("messages", [])
        return {
            "summary": _heuristic_summary(msgs),
            "behaviors": _heuristic_behavior_detection(msgs),
        }
