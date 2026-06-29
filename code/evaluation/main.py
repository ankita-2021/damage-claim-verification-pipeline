import pandas as pd
from pathlib import Path

SAMPLE_CLAIMS = Path("../dataset/sample_claims.csv")
SAMPLE_OUTPUT = Path("../code/evaluation/sample_output.csv")

EVAL_FIELDS = [
    "evidence_standard_met",
    "issue_type",
    "object_part",
    "claim_status",
    "valid_image",
    "severity",
]

def evaluate():
    expected = pd.read_csv(SAMPLE_CLAIMS)
    predicted = pd.read_csv(SAMPLE_OUTPUT)
 
    if len(expected) != len(predicted):
        print(f"[WARN] Row count mismatch: expected {len(expected)}, got {len(predicted)}")
 
    total = len(expected)
    print(f"\n{'='*50}")
    print(f"EVALUATION RESULTS ({total} sample claims)")
    print(f"{'='*50}\n")
 
    # Field-wise accuracy check...
    for field in EVAL_FIELDS:
        if field not in expected.columns or field not in predicted.columns:
            print(f"  {field}: MISSING in one of the files")
            continue
        # Normalize booleans....
        exp_col = expected[field].astype(str).str.lower().str.strip()
        pred_col = predicted[field].astype(str).str.lower().str.strip()
        matches = (exp_col == pred_col).sum()
        acc = matches / total * 100
        print(f"  {field:35s}: {matches}/{total} = {acc:.1f}%")
 
    # Overall: claim_status is the most important....
    exp_status = expected["claim_status"].str.lower().str.strip()
    pred_status = predicted["claim_status"].str.lower().str.strip()
    status_acc = (exp_status == pred_status).sum() / total * 100
    print(f"\n  → CLAIM STATUS ACCURACY: {status_acc:.1f}%  ← most important")
 
    # Show mismatches for claim_status....
    print(f"\n{'='*50}")
    print("CLAIM STATUS MISMATCHES:")
    print(f"{'='*50}")
    for i, (e, p) in enumerate(zip(exp_status, pred_status)):
        if e != p:
            uid = expected.iloc[i]["user_id"]
            print(f"  Row {i+1} ({uid}): expected={e}, predicted={p}")
 
    print(f"\n✓ Evaluation complete.")
 
if __name__ == "__main__":
    evaluate()