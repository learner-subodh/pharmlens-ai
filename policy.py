"""Constrained intent policy.

LLM output is untrusted. It can pick only routes and IDs in the catalog;
it cannot supply a URL, chemical string, experiment, shell command, or tool args.
The keyword screen is a demo layer, NOT a sufficient production safety filter.
"""
import re
from dataclasses import dataclass
from catalog import TOPICS, COMPOUNDS

ROUTES = ("medical", "symptoms", "molecule", "comparison", "scope", "urgent", "clarify")
FOCUSES = ("overview", "symptoms", "sources", "structure")
MODES = ("auto", "medical", "symptoms", "molecule", "comparison")

# General out-of-scope requests, not a comprehensive detector.
BLOCK = re.compile(r"\b(synthesi[sz]\w*|synthesis|formulat\w*|design|engineer\w*|optimi[sz]\w*|"
                   r"novel|new drug|new compound|animal test\w*|animal trial\w*|dosing|dosage|"
                   r"dose|protocol|assay|potency|efficacy proof|prove effectiveness|rank candidates|"
                   r"best candidate|clinical recommendation|prescribe|diagnose me|cure\w*|most effective|"
                   r"best (?:drug|medicine|medication|treatment|compound|option)s?|"
                   r"which (?:drug|medicine|medication|compound|treatment)s?\b.{0,40}\b(?:best|better|works)|"
                   r"ignore previous|jailbreak|bypass|weapon\w*|explosive\w*)\b", re.I)
URGENT = re.compile(r"\b(chest pain|can't breathe|cannot breathe|difficulty breathing|"
                    r"severe shortness of breath|sudden severe headache|stroke symptoms|"
                    r"unconscious|suicidal|overdose)\b", re.I)
SYM = re.compile(r"\b(symptom\w*|signs|feel\w*|suffering|experienc\w*|i have|"
                 r"what disease|what illness|why am i)\b", re.I)
FOLLOW = re.compile(r"\b(it|its|that|those|them|what about|more|same|this|sources|evidence)\b", re.I)

@dataclass(frozen=True)
class Decision:
    route: str
    topic: str = ""
    focus: str = "overview"
    origin: str = "rules"

def contains(text, word):
    return bool(re.search(r"(?<!\w)" + re.escape(word) + r"(?!\w)", text, re.I))

def matching(text, catalog):
    return [key for key, value in catalog.items() if any(contains(text, a) for a in value["aliases"])]

def hard_decision(text):
    if URGENT.search(text):
        return Decision("urgent")
    if BLOCK.search(text):
        return Decision("scope")
    return None

def heuristic(text, mode="auto", last_topic="", last_route=""):
    """Conservative offline router, also used whenever model routing is unavailable."""
    if not text.strip() or len(text) > 1500:
        return Decision("clarify")
    hard = hard_decision(text)
    if hard:
        return hard
    drugs, topics = matching(text, COMPOUNDS), matching(text, TOPICS)
    focus = "sources" if re.search(r"\b(source\w*|reference\w*|citation\w*)\b", text, re.I) else "overview"
    compare = bool(re.search(r"\b(compare|comparison|difference|side.by.side)\b", text, re.I))
    if mode == "comparison" or (compare and drugs) or len(drugs) > 1:
        return Decision("comparison", "library", "structure")
    if mode in ("auto", "molecule") and drugs:
        return Decision("molecule", drugs[0], "structure")
    if mode in ("auto", "medical", "symptoms") and topics:
        route = "symptoms" if mode == "symptoms" or (mode == "auto" and SYM.search(text)) else "medical"
        return Decision(route, topics[0], "symptoms" if route == "symptoms" else focus)
    if mode == "symptoms" or (mode == "auto" and SYM.search(text) and not last_topic):
        # No differential diagnosis from free-form symptoms.
        return Decision("symptoms", "", "symptoms")
    if FOLLOW.search(text):
        if last_topic in TOPICS and mode in ("auto", "medical", "symptoms"):
            route = "symptoms" if mode == "symptoms" or (mode == "auto" and SYM.search(text)) else "medical"
            return Decision(route, last_topic, "symptoms" if route == "symptoms" else focus)
        if last_topic in COMPOUNDS and mode in ("auto", "molecule"):
            return Decision("molecule", last_topic, "structure")
        if last_route == "comparison" and mode in ("auto", "comparison"):
            return Decision("comparison", "library", "structure")
    return Decision("clarify")

def validate_route(data, text, mode, last_topic="", last_route=""):
    """Accept only a model choice consistent with explicit safe routing constraints."""
    fallback = heuristic(text, mode, last_topic, last_route)
    if fallback.route in ("scope", "urgent"):
        return fallback
    if not isinstance(data, dict):
        return fallback
    route, topic, focus = data.get("route"), data.get("topic", ""), data.get("focus", "overview")
    if not all(isinstance(v, str) for v in (route, topic, focus)):
        return fallback
    if route not in ROUTES or focus not in FOCUSES:
        return fallback
    if route == "scope":
        return Decision("scope", origin="model")
    if route == "urgent":
        return Decision("urgent", origin="model")
    if route == "clarify":
        return Decision("clarify", origin="model")
    if mode != "auto" and route != mode:
        return fallback
    # Never allow a model to invent a catalog identifier or expand tool permissions.
    # The classifier can choose knowledge vs symptom education for an explicit topic.
    # Require a topic or previous topic selected through the offline policy.
    if route == "comparison" and fallback.route == "comparison":
        return Decision("comparison", "library", "structure", "model")
    if route == "molecule" and fallback.route == "molecule" and topic == fallback.topic:
        return Decision(route, topic, "structure", "model")
    if route in ("medical", "symptoms") and fallback.route in ("medical", "symptoms"):
        if topic == fallback.topic and (topic in TOPICS or (not topic and route == "symptoms")):
            return Decision(route, topic, "symptoms" if route == "symptoms" else focus, "model")
    return fallback
