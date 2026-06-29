"""
Damage Claim Verification — Agentic Pipeline
LangGraph + LangChain + ChromaDB RAG + Gemini Flash (VLM)

Install:
    pip install langgraph langchain langchain-google-genai chromadb sentence-transformers

Run:
    python langgraph_pipeline.py test     # → output.csv
    python langgraph_pipeline.py sample   # → evaluation/sample_output.csv
"""

import os
import json
import time
import base64
import pandas as pd
from pathlib import Path
from typing import TypedDict, Optional, List, Any
from dotenv import load_dotenv
from PIL import Image

# ── LangGraph / LangChain ─────────────────────────────────────────────────────
from langgraph.graph import StateGraph, END
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage

# ── ChromaDB RAG ──────────────────────────────────────────────────────────────
import chromadb
from chromadb.utils import embedding_functions

# ── Config ────────────────────────────────────────────────────────────────────
load_dotenv()

DATASET_DIR   = Path("../dataset")
CLAIMS_CSV    = DATASET_DIR / "claims.csv"
USER_HIST_CSV = DATASET_DIR / "user_history.csv"
EVIDENCE_CSV  = DATASET_DIR / "evidence_requirements.csv"
OUTPUT_CSV    = Path("../output.csv")

MODEL_NAME        = "gemini-2.5-flash"
RATE_LIMIT_DELAY  = 6   # 10 RPM free tier → 6s safe

OUTPUT_COLUMNS = [
    "user_id", "image_paths", "user_claim", "claim_object",
    "evidence_standard_met", "evidence_standard_met_reason",
    "risk_flags", "issue_type", "object_part", "claim_status",
    "claim_status_justification", "supporting_image_ids",
    "valid_image", "severity"
]

ALLOWED_CLAIM_STATUS  = {"supported", "contradicted", "not_enough_information"}
ALLOWED_ISSUE_TYPE    = {"dent","scratch","crack","glass_shatter","broken_part",
                         "missing_part","torn_packaging","crushed_packaging",
                         "water_damage","stain","none","unknown"}
ALLOWED_SEVERITY      = {"none","low","medium","high","unknown"}
CAR_PARTS     = {"front_bumper","rear_bumper","door","hood","windshield","side_mirror",
                 "headlight","taillight","fender","quarter_panel","body","unknown"}
LAPTOP_PARTS  = {"screen","keyboard","trackpad","hinge","lid","corner","port","base","body","unknown"}
PACKAGE_PARTS = {"box","package_corner","package_side","seal","label","contents","item","unknown"}
VALID_RISK_FLAGS = {"none","blurry_image","cropped_or_obstructed","low_light_or_glare",
                    "wrong_angle","wrong_object","wrong_object_part","damage_not_visible",
                    "claim_mismatch","possible_manipulation","non_original_image",
                    "text_instruction_present","user_history_risk","manual_review_required"}

# ─────────────────────────────────────────────────────────────────────────────
# STATE — shared across all LangGraph agents
# ─────────────────────────────────────────────────────────────────────────────

class ClaimState(TypedDict):
    # ── inputs ──
    user_id:       str
    image_paths:   str
    user_claim:    str
    claim_object:  str

    # ── agent 1: ClaimExtractor ──
    extracted_claim:   str
    claim_keywords:    List[str]

    # ── agent 2: EvidenceRetriever (RAG) ──
    retrieved_rules:   str
    user_history_text: str
    has_risk:          bool

    # ── agent 3: VLMAnalyzer ──
    vlm_raw:      dict

    # ── agent 4: RiskAssessor ──
    risk_flags:   str

    # ── agent 5: DecisionMaker ──
    final_output: dict

    # ── error handling ──
    error: Optional[str]


# ─────────────────────────────────────────────────────────────────────────────
# RAG SETUP — ChromaDB + sentence-transformers
# ─────────────────────────────────────────────────────────────────────────────

def build_rag_store(evidence_df: pd.DataFrame, user_history_df: pd.DataFrame):
    """
    Load evidence requirements + user history into ChromaDB.
    Returns two retrievers: evidence_collection, history_collection.
    """
    ef = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    chroma_client = chromadb.Client()

    # ── Evidence Requirements Collection ──
    ev_col = chroma_client.get_or_create_collection(
        name="evidence_requirements",
        embedding_function=ef
    )
    if ev_col.count() == 0:
        docs, ids, metas = [], [], []
        for _, row in evidence_df.iterrows():
            text = (f"Object: {row['claim_object']} | "
                    f"Applies to: {row['applies_to']} | "
                    f"Minimum evidence: {row['minimum_image_evidence']}")
            docs.append(text)
            ids.append(str(row["requirement_id"]))
            metas.append({"claim_object": row["claim_object"],
                          "applies_to": row["applies_to"]})
        ev_col.add(documents=docs, ids=ids, metadatas=metas)
        print(f"[RAG] Indexed {len(docs)} evidence rules into ChromaDB")

    # ── User History Collection ──
    hist_col = chroma_client.get_or_create_collection(
        name="user_history",
        embedding_function=ef
    )
    if hist_col.count() == 0:
        docs, ids, metas = [], [], []
        for _, row in user_history_df.iterrows():
            text = (f"User {row['user_id']}: "
                    f"past_claims={row['past_claim_count']}, "
                    f"accepted={row['accept_claim']}, "
                    f"rejected={row['rejected_claim']}, "
                    f"last_90_days={row['last_90_days_claim_count']}, "
                    f"flags={row['history_flags']}, "
                    f"summary={row['history_summary']}")
            docs.append(text)
            ids.append(str(row["user_id"]))
            metas.append({"user_id": str(row["user_id"])})
        hist_col.add(documents=docs, ids=ids, metadatas=metas)
        print(f"[RAG] Indexed {len(docs)} user histories into ChromaDB")

    return ev_col, hist_col


def retrieve_evidence_rules(ev_col, claim_object: str, claim_text: str, n=5) -> str:
    """RAG: retrieve top-N relevant evidence rules for this claim."""
    query = f"{claim_object} {claim_text}"
    results = ev_col.query(query_texts=[query], n_results=min(n, ev_col.count()))
    rules = results["documents"][0] if results["documents"] else []
    return "\n".join([f"  - {r}" for r in rules]) if rules else "No specific rules found."


def retrieve_user_history(hist_col, user_id: str) -> tuple[str, bool]:
    """RAG: fetch user history by user_id."""
    try:
        result = hist_col.get(ids=[str(user_id)])
        if result["documents"]:
            text = result["documents"][0]
            has_risk = "flags=" in text and not text.split("flags=")[1].split(",")[0].strip() in ("none", "nan", "")
            return text, has_risk
    except Exception:
        pass
    return "No history found.", False


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def load_images_as_b64(image_paths_raw: str) -> list:
    """Load images, return list of (image_id, base64_data, mime_type)."""
    paths = [p.strip() for p in image_paths_raw.split(";")]
    images = []
    for p in paths:
        full = DATASET_DIR / p
        img_id = Path(p).stem
        if not full.exists():
            print(f"  [WARN] Image not found: {full}")
            continue
        with open(full, "rb") as f:
            b64 = base64.b64encode(f.read()).decode("utf-8")
        mime = "image/jpeg" if str(full).lower().endswith((".jpg","jpeg")) else "image/png"
        images.append((img_id, b64, mime))
    return images


def validate_and_fix(result: dict, claim_object: str) -> dict:
    if result.get("claim_status") not in ALLOWED_CLAIM_STATUS:
        result["claim_status"] = "not_enough_information"
    if result.get("issue_type") not in ALLOWED_ISSUE_TYPE:
        result["issue_type"] = "unknown"
    part_map = {"car": CAR_PARTS, "laptop": LAPTOP_PARTS, "package": PACKAGE_PARTS}
    if result.get("object_part") not in part_map.get(claim_object, set()):
        result["object_part"] = "unknown"
    if result.get("severity") not in ALLOWED_SEVERITY:
        result["severity"] = "unknown"
    for bf in ["valid_image", "evidence_standard_met"]:
        val = result.get(bf)
        if isinstance(val, str):
            result[bf] = val.lower() == "true"
        elif not isinstance(val, bool):
            result[bf] = False
    flags_raw = str(result.get("risk_flags", "none"))
    flags = [f.strip() for f in flags_raw.split(";")]
    valid = [f for f in flags if f in VALID_RISK_FLAGS]
    result["risk_flags"] = ";".join(valid) if valid else "none"
    if not result.get("supporting_image_ids"):
        result["supporting_image_ids"] = "none"
    return result


# ─────────────────────────────────────────────────────────────────────────────
# AGENTS
# ─────────────────────────────────────────────────────────────────────────────

# Shared LLM (text-only, for non-vision agents)
_llm = None

def get_llm():
    global _llm
    if _llm is None:
        _llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=os.getenv("GEMINI_API_KEY"),
            temperature=0
        )
    return _llm


# ── Agent 1: ClaimExtractor ───────────────────────────────────────────────────

def agent_claim_extractor(state: ClaimState) -> ClaimState:
    """
    Extracts the core damage claim and keywords from the user conversation.
    Pure text — no images needed.
    """
    print(f"  [Agent 1] ClaimExtractor...")
    llm = get_llm()
    prompt = f"""Extract the core damage claim from this conversation.
Return ONLY valid JSON:
{{
  "extracted_claim": "one sentence describing what the user says is damaged and how",
  "claim_keywords": ["keyword1", "keyword2", "keyword3"]
}}

Object type: {state['claim_object']}
User conversation: {state['user_claim']}"""

    for attempt in range(3):
        try:
            response = llm.invoke([HumanMessage(content=prompt)])
            raw = response.content.strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            parsed = json.loads(raw.strip())
            state["extracted_claim"]  = parsed.get("extracted_claim", state["user_claim"])
            state["claim_keywords"]   = parsed.get("claim_keywords", [])
            return state
        except Exception as e:
            if "429" in str(e):
                time.sleep(30 * (attempt + 1))
            else:
                break

    # fallback
    state["extracted_claim"] = state["user_claim"]
    state["claim_keywords"]  = []
    return state


# ── Agent 2: EvidenceRetriever (RAG) ─────────────────────────────────────────

def make_agent_evidence_retriever(ev_col, hist_col):
    """Factory — injects ChromaDB collections into the agent closure."""

    def agent_evidence_retriever(state: ClaimState) -> ClaimState:
        """
        RAG agent: retrieves relevant evidence rules + user history from ChromaDB.
        No LLM call needed — pure vector search.
        """
        print(f"  [Agent 2] EvidenceRetriever (RAG)...")
        query = f"{state['claim_object']} {state['extracted_claim']}"
        rules   = retrieve_evidence_rules(ev_col, state["claim_object"], query)
        history, has_risk = retrieve_user_history(hist_col, state["user_id"])
        state["retrieved_rules"]   = rules
        state["user_history_text"] = history
        state["has_risk"]          = has_risk
        return state

    return agent_evidence_retriever


# ── Agent 3: VLMAnalyzer ──────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are a damage claim verification expert who analyzes images and conversations to approve or reject insurance/warranty claims.

YOUR ONLY JOB: Look at the submitted images carefully. Decide if what the user says happened is actually visible in the images.

CORE RULES:
1. Images are the PRIMARY truth.
2. User history = risk context only. Never reject a valid claim based on history alone.
3. Be specific: mention which image IDs support your decision.
4. Never invent damage. Never deny damage that clearly exists.

DECISION LOGIC:
- If claimed part visible + damage matches claim → supported
- If claimed part clearly undamaged → contradicted (damage_not_visible)
- If cannot assess → not_enough_information

SEVERITY: none=no damage, low=minor, medium=noticeable (default), high=severe/shattered/snapped
Return ONLY valid JSON."""


def agent_vlm_analyzer(state: ClaimState) -> ClaimState:
    """
    VLM agent: sends images + context to Gemini Flash for visual analysis.
    Core intelligence of the pipeline.
    """
    print(f"  [Agent 3] VLMAnalyzer (Gemini Flash VLM)...")

    image_paths_raw = state["image_paths"]
    images_data     = load_images_as_b64(image_paths_raw)
    image_ids       = [img[0] for img in images_data]

    risk_hint = (
        "\n⚠️ USER HAS RISK FLAGS → add user_history_risk to risk_flags. "
        "Base claim_status on VISUAL EVIDENCE only."
        if state.get("has_risk") else ""
    )

    claim_lower = state["user_claim"].lower()
    missing_hint = ""
    if state["claim_object"] == "package" and any(
        w in claim_lower for w in ["not inside","missing","wasn't there","not found","could not find"]
    ):
        missing_hint = ("\n⚠️ MISSING CONTENTS CLAIM: If images only show box exterior, "
                        "you CANNOT verify contents → not_enough_information + evidence_standard_met=false")

    prompt_text = f"""CLAIM TO VERIFY:
Object type: {state['claim_object']}
Extracted claim: {state['extracted_claim']}
Original conversation: {state['user_claim']}

USER HISTORY (retrieved via RAG):
{state['user_history_text']}{risk_hint}

RELEVANT EVIDENCE REQUIREMENTS (retrieved via RAG):
{state['retrieved_rules']}

SUBMITTED IMAGE IDs: {', '.join(image_ids)}
(All images attached. Analyze each carefully by its ID.)
{missing_hint}

Return ONLY valid JSON:
{{
  "evidence_standard_met": true or false,
  "evidence_standard_met_reason": "one sentence",
  "issue_type": "exact allowed value",
  "object_part": "exact allowed value for {state['claim_object']}",
  "claim_status": "supported or contradicted or not_enough_information",
  "claim_status_justification": "2-3 sentences grounded in image evidence, mention image IDs",
  "supporting_image_ids": "semicolon-separated IDs or none",
  "valid_image": true or false,
  "severity": "none or low or medium or high or unknown"
}}"""

    # Build multimodal content for Gemini
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

    contents = [prompt_text]
    for (img_id, b64_data, mime) in images_data:
        contents.append(
            types.Part.from_bytes(data=base64.b64decode(b64_data), mime_type=mime)
        )

    for attempt in range(6):
        try:
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    response_mime_type="application/json"
                )
            )
            raw = response.text.strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            state["vlm_raw"] = json.loads(raw.strip())
            return state

        except Exception as e:
            err = str(e)
            if "429" in err:
                wait = 65 * (attempt + 1)
                print(f"    [RATE LIMIT] Waiting {wait}s (attempt {attempt+1}/6)...")
                time.sleep(wait)
            elif "503" in err or "500" in err:
                time.sleep(30)
            else:
                raise e

    state["vlm_raw"] = {}
    state["error"] = "VLM max retries exceeded"
    return state


# ── Agent 4: RiskAssessor ─────────────────────────────────────────────────────

def agent_risk_assessor(state: ClaimState) -> ClaimState:
    """
    Risk agent: merges VLM risk flags with user history risk context.
    Rule-based — no LLM call needed.
    """
    print(f"  [Agent 4] RiskAssessor...")

    vlm_flags = str(state["vlm_raw"].get("risk_flags", "none"))
    flags_set  = set(f.strip() for f in vlm_flags.split(";") if f.strip())

    # Add user history risk if detected by RAG
    if state.get("has_risk"):
        flags_set.add("user_history_risk")

    # Add manual_review_required if contradicted + flags present
    claim_status = state["vlm_raw"].get("claim_status", "")
    if claim_status == "contradicted" and len(flags_set) > 0 and "none" not in flags_set:
        flags_set.add("manual_review_required")

    # Add manual_review if non_original or text_instruction detected
    if "non_original_image" in flags_set or "text_instruction_present" in flags_set:
        flags_set.add("manual_review_required")

    valid_flags = [f for f in flags_set if f in VALID_RISK_FLAGS]
    state["risk_flags"] = ";".join(valid_flags) if valid_flags else "none"
    return state


# ── Agent 5: DecisionMaker ────────────────────────────────────────────────────

def agent_decision_maker(state: ClaimState) -> ClaimState:
    """
    Final agent: assembles and validates the complete output.
    Merges VLM output + risk flags → final decision.
    """
    print(f"  [Agent 5] DecisionMaker...")

    vlm = state.get("vlm_raw", {})
    if not vlm:
        # Error fallback
        state["final_output"] = {
            "user_id":                    state["user_id"],
            "image_paths":                state["image_paths"],
            "user_claim":                 state["user_claim"],
            "claim_object":               state["claim_object"],
            "evidence_standard_met":      False,
            "evidence_standard_met_reason": "Processing error",
            "risk_flags":                 "manual_review_required",
            "issue_type":                 "unknown",
            "object_part":                "unknown",
            "claim_status":               "not_enough_information",
            "claim_status_justification": f"System error: {state.get('error', 'unknown')}",
            "supporting_image_ids":       "none",
            "valid_image":                False,
            "severity":                   "unknown"
        }
        return state

    result = {**vlm}
    result["risk_flags"] = state["risk_flags"]  # use RiskAssessor output
    result = validate_and_fix(result, state["claim_object"])

    result["user_id"]       = state["user_id"]
    result["image_paths"]   = state["image_paths"]
    result["user_claim"]    = state["user_claim"]
    result["claim_object"]  = state["claim_object"]

    state["final_output"] = result
    return state


# ─────────────────────────────────────────────────────────────────────────────
# BUILD LANGGRAPH
# ─────────────────────────────────────────────────────────────────────────────

def build_graph(ev_col, hist_col):
    """
    Builds the LangGraph StateGraph with 5 agents:
    ClaimExtractor → EvidenceRetriever → VLMAnalyzer → RiskAssessor → DecisionMaker
    """
    graph = StateGraph(ClaimState)

    graph.add_node("claim_extractor",     agent_claim_extractor)
    graph.add_node("evidence_retriever",  make_agent_evidence_retriever(ev_col, hist_col))
    graph.add_node("vlm_analyzer",        agent_vlm_analyzer)
    graph.add_node("risk_assessor",       agent_risk_assessor)
    graph.add_node("decision_maker",      agent_decision_maker)

    graph.set_entry_point("claim_extractor")
    graph.add_edge("claim_extractor",    "evidence_retriever")
    graph.add_edge("evidence_retriever", "vlm_analyzer")
    graph.add_edge("vlm_analyzer",       "risk_assessor")
    graph.add_edge("risk_assessor",      "decision_maker")
    graph.add_edge("decision_maker",     END)

    return graph.compile()


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def run(mode: str = "test"):
    print(f"\n{'='*55}")
    print(f"  Damage Claim Verification — Agentic LangGraph Pipeline")
    print(f"  Mode: {mode.upper()} | Model: {MODEL_NAME}")
    print(f"{'='*55}\n")

    # Load CSVs
    claims_path = DATASET_DIR / ("sample_claims.csv" if mode == "sample" else "claims.csv")
    out_path    = Path("evaluation/sample_output.csv") if mode == "sample" else OUTPUT_CSV

    claims_df      = pd.read_csv(claims_path)[["user_id","image_paths","user_claim","claim_object"]]
    user_history_df = pd.read_csv(USER_HIST_CSV)
    evidence_df     = pd.read_csv(EVIDENCE_CSV)

    # Build RAG store
    print("[RAG] Building ChromaDB vector store...")
    ev_col, hist_col = build_rag_store(evidence_df, user_history_df)

    # Build LangGraph
    print("[GRAPH] Compiling LangGraph pipeline...\n")
    pipeline = build_graph(ev_col, hist_col)

    # Resume logic — skip already processed rows
    results = []
    done_keys = set()
    if out_path.exists():
        try:
            prev = pd.read_csv(out_path)
            for _, r in prev.iterrows():
                key = (str(r["user_id"]), str(r["image_paths"]))
                done_keys.add(key)
                results.append(r.to_dict())
            print(f"[RESUME] Skipping {len(done_keys)} already-processed rows.\n")
        except Exception:
            pass

    total = len(claims_df)
    for i, (_, row) in enumerate(claims_df.iterrows()):
        key = (str(row["user_id"]), str(row["image_paths"]))
        if key in done_keys:
            continue

        print(f"\n[{i+1}/{total}] {row['user_id']} | {row['claim_object']}")
        print(f"  Claim: {str(row['user_claim'])[:80]}...")

        # Initial state
        initial_state: ClaimState = {
            "user_id":          str(row["user_id"]),
            "image_paths":      str(row["image_paths"]),
            "user_claim":       str(row["user_claim"]),
            "claim_object":     str(row["claim_object"]),
            "extracted_claim":  "",
            "claim_keywords":   [],
            "retrieved_rules":  "",
            "user_history_text": "",
            "has_risk":         False,
            "vlm_raw":          {},
            "risk_flags":       "none",
            "final_output":     {},
            "error":            None,
        }

        try:
            final_state = pipeline.invoke(initial_state)
            result = final_state["final_output"]
        except Exception as e:
            print(f"  [ERROR] Pipeline failed: {e}")
            result = {
                "user_id": row["user_id"], "image_paths": row["image_paths"],
                "user_claim": row["user_claim"], "claim_object": row["claim_object"],
                "evidence_standard_met": False, "evidence_standard_met_reason": "Pipeline error",
                "risk_flags": "manual_review_required", "issue_type": "unknown",
                "object_part": "unknown", "claim_status": "not_enough_information",
                "claim_status_justification": f"Error: {str(e)[:100]}",
                "supporting_image_ids": "none", "valid_image": False, "severity": "unknown"
            }

        results.append(result)
        print(f"  → {result.get('claim_status')} | {result.get('issue_type')} | severity: {result.get('severity')}")

        # Save after every row
        out_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(results)[OUTPUT_COLUMNS].to_csv(out_path, index=False)

        time.sleep(RATE_LIMIT_DELAY)

    pd.DataFrame(results)[OUTPUT_COLUMNS].to_csv(out_path, index=False)
    print(f"\n✓ Done! Output → {out_path} ({len(results)} rows)")


if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "test"
    run(mode)
