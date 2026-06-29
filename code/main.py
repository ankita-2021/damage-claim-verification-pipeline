import os
import json
import time
import base64
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from google.genai import types
from PIL import Image
from prompts import SYSTEM_PROMPT, build_claim_prompt

# ── Config ────────────────────────────────────────────────────────────────────
load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))

DATASET_DIR = Path("../dataset")
# CLAIMS_CSV = DATASET_DIR / "claims.csv"
CLAIMS_CSV = DATASET_DIR / "claims_remaining.csv"
USER_HISTORY_CSV = DATASET_DIR / "user_history.csv"
EVIDENCE_CSV = DATASET_DIR / "evidence_requirements.csv"
OUTPUT_CSV = Path("../output.csv")

# ✅ CHANGE 1: gemini-2.5-flash — free tier, much better vision
MODEL_NAME = "gemini-2.5-flash"
RATE_LIMIT_DELAY = 5  # gemini-2.5-flash free: 10 RPM, so 6s safe

OUTPUT_COLUMNS = [
    "user_id", "image_paths", "user_claim", "claim_object",
    "evidence_standard_met", "evidence_standard_met_reason",
    "risk_flags", "issue_type", "object_part", "claim_status",
    "claim_status_justification", "supporting_image_ids",
    "valid_image", "severity"
]

ALLOWED = {
    "claim_status": {"supported", "contradicted", "not_enough_information"},
    "issue_type": {"dent", "scratch", "crack", "glass_shatter", "broken_part",
                   "missing_part", "torn_packaging", "crushed_packaging",
                   "water_damage", "stain", "none", "unknown"},
    "severity": {"none", "low", "medium", "high", "unknown"},
    "valid_image": {True, False},
    "evidence_standard_met": {True, False},
}

CAR_PARTS = {"front_bumper","rear_bumper","door","hood","windshield","side_mirror",
             "headlight","taillight","fender","quarter_panel","body","unknown"}
LAPTOP_PARTS = {"screen","keyboard","trackpad","hinge","lid","corner","port","base","body","unknown"}
PACKAGE_PARTS = {"box","package_corner","package_side","seal","label","contents","item","unknown"}

VALID_RISK_FLAGS = {"none","blurry_image","cropped_or_obstructed","low_light_or_glare",
                    "wrong_angle","wrong_object","wrong_object_part","damage_not_visible",
                    "claim_mismatch","possible_manipulation","non_original_image",
                    "text_instruction_present","user_history_risk","manual_review_required"}

# ── Helpers ───────────────────────────────────────────────────────────────────

def load_image(image_path: str):
    full_path = DATASET_DIR / image_path
    if not full_path.exists():
        print(f"  [WARN] Image not found: {full_path}")
        return None
    return Image.open(full_path)

def get_image_id(image_path: str) -> str:
    return Path(image_path).stem

def get_user_history(user_history_df: pd.DataFrame, user_id: str):
    row = user_history_df[user_history_df["user_id"] == user_id]
    if row.empty:
        return None
    return row.iloc[0].to_dict()

def get_evidence_requirements(evidence_df: pd.DataFrame, claim_object: str) -> list:
    mask = (evidence_df["claim_object"] == claim_object) | (evidence_df["claim_object"] == "all")
    return evidence_df[mask].to_dict("records")

def validate_and_fix(result: dict, claim_object: str) -> dict:
    if result.get("claim_status") not in ALLOWED["claim_status"]:
        result["claim_status"] = "not_enough_information"

    if result.get("issue_type") not in ALLOWED["issue_type"]:
        result["issue_type"] = "unknown"

    part_map = {"car": CAR_PARTS, "laptop": LAPTOP_PARTS, "package": PACKAGE_PARTS}
    valid_parts = part_map.get(claim_object, set())
    if result.get("object_part") not in valid_parts:
        result["object_part"] = "unknown"

    if result.get("severity") not in ALLOWED["severity"]:
        result["severity"] = "unknown"

    for bool_field in ["valid_image", "evidence_standard_met"]:
        val = result.get(bool_field)
        if isinstance(val, str):
            result[bool_field] = val.lower() == "true"
        elif not isinstance(val, bool):
            result[bool_field] = False

    flags_raw = str(result.get("risk_flags", "none"))
    flags = [f.strip() for f in flags_raw.split(";")]
    valid_flags = [f for f in flags if f in VALID_RISK_FLAGS]
    result["risk_flags"] = ";".join(valid_flags) if valid_flags else "none"

    if not result.get("supporting_image_ids"):
        result["supporting_image_ids"] = "none"

    return result

# ── Gemini Call ───────────────────────────────────────────────────────────────

def call_gemini(prompt: str, images: list) -> dict:
    for attempt in range(6):
        try:
            contents = [prompt] + [img for img in images if img is not None]
            response = client.models.generate_content(
                model=MODEL_NAME,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_PROMPT,
                    # ✅ CHANGE 2: force JSON output
                    response_mime_type="application/json"
                )
            )
            raw = response.text.strip()

            # Strip markdown fences if any
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if raw.startswith("json"):
                    raw = raw[4:]
            raw = raw.strip()

            return json.loads(raw)

        except Exception as e:
            err = str(e)
            if "429" in err:
                # Extract retry delay if present, else use exponential backoff
                wait = 65 * (attempt + 1)
                print(f"  [RATE LIMIT] Waiting {wait}s... (attempt {attempt+1}/6)")
                time.sleep(wait)
            elif "503" in err or "500" in err:
                wait = 30
                print(f"  [SERVER ERROR] Waiting {wait}s... (attempt {attempt+1}/6)")
                time.sleep(wait)
            else:
                raise e

    raise Exception("Max retries exceeded")

# ── Process Single Claim ──────────────────────────────────────────────────────

def process_claim(row: pd.Series, user_history_df: pd.DataFrame,
                  evidence_df: pd.DataFrame) -> dict:
    user_id = row["user_id"]
    image_paths_raw = row["image_paths"]
    user_claim = row["user_claim"]
    claim_object = row["claim_object"]

    image_paths = [p.strip() for p in image_paths_raw.split(";")]
    image_ids = [get_image_id(p) for p in image_paths]
    images = [load_image(p) for p in image_paths]

    user_history = get_user_history(user_history_df, user_id)
    evidence_reqs = get_evidence_requirements(evidence_df, claim_object)
    prompt = build_claim_prompt(user_claim, claim_object, user_history, evidence_reqs, image_ids)

    try:
        result = call_gemini(prompt, images)
        result = validate_and_fix(result, claim_object)
    except Exception as e:
        print(f"  [ERROR] {user_id}: {e}")
        result = {
            "evidence_standard_met": False,
            "evidence_standard_met_reason": "Processing error",
            "risk_flags": "manual_review_required",
            "issue_type": "unknown",
            "object_part": "unknown",
            "claim_status": "not_enough_information",
            "claim_status_justification": f"System error: {str(e)[:100]}",
            "supporting_image_ids": "none",
            "valid_image": False,
            "severity": "unknown"
        }

    result["user_id"] = user_id
    result["image_paths"] = image_paths_raw
    result["user_claim"] = user_claim
    result["claim_object"] = claim_object
    return result

# ── Main ──────────────────────────────────────────────────────────────────────

def run(mode: str = "test"):
    print(f"\n{'='*50}")
    print(f"Mode: {mode.upper()} | Model: {MODEL_NAME}")
    print(f"{'='*50}\n")

    if mode == "sample":
        claims_path = DATASET_DIR / "sample_claims.csv"
        out_path = Path("evaluation/sample_output.csv")
    else:
        claims_path = CLAIMS_CSV
        out_path = OUTPUT_CSV

    claims_df = pd.read_csv(claims_path)
    input_cols = ["user_id", "image_paths", "user_claim", "claim_object"]
    claims_df = claims_df[input_cols]

    user_history_df = pd.read_csv(USER_HISTORY_CSV)
    evidence_df = pd.read_csv(EVIDENCE_CSV)

    # ── RESUME LOGIC: skip rows already processed in a previous partial run ──
    results = []
    already_done_keys = set()
    if out_path.exists():
        try:
            prev_df = pd.read_csv(out_path)
            for _, r in prev_df.iterrows():
                key = (str(r["user_id"]), str(r["image_paths"]))
                already_done_keys.add(key)
                results.append(r.to_dict())
            print(f"[RESUME] Found {len(already_done_keys)} already-processed rows. Skipping those.\n")
        except Exception as e:
            print(f"[RESUME] Could not read existing output ({e}), starting fresh.\n")

    print(f"Processing {len(claims_df)} claims total ({len(already_done_keys)} already done)...\n")

    for i, (_, row) in enumerate(claims_df.iterrows()):
        key = (str(row["user_id"]), str(row["image_paths"]))
        if key in already_done_keys:
            continue

        print(f"[{i+1}/{len(claims_df)}] {row['user_id']} | {row['claim_object']}")
        result = process_claim(row, user_history_df, evidence_df)
        results.append(result)
        print(f"  → {result['claim_status']} | {result['issue_type']} | severity: {result['severity']}")

        # Save incrementally after EVERY row so a crash never loses progress
        partial_df = pd.DataFrame(results)[OUTPUT_COLUMNS]
        out_path.parent.mkdir(parents=True, exist_ok=True)
        partial_df.to_csv(out_path, index=False)

        time.sleep(RATE_LIMIT_DELAY)

    output_df = pd.DataFrame(results)[OUTPUT_COLUMNS]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    output_df.to_csv(out_path, index=False)
    print(f"\n✓ Output written to {out_path}")
    print(f"  Total: {len(output_df)} claims")

if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "test"
    run(mode)