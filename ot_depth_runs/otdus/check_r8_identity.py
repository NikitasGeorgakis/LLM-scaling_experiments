"""Check the archived R8 V2 log separately from the new eight-block tests."""
import argparse
import json
from pathlib import Path

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("record", type=Path, help="R8 preflight.json or V2 extract")
    args = parser.parse_args()
    data = json.loads(args.record.read_text(encoding="utf-8"))
    if data["plan_sha256"] != "13ea9b1ff4f1c8a8bff0a44682f9a9a8b145b161f7ef83ed2e1b9cff8665c75d":
        raise ValueError("Unexpected archived R8 plan")
    if data["r8_constructions_sha256"] != "830ffe4f85c227409815e472d71643cd32f5aa36157dd8374ea71c9dc308479a":
        raise ValueError("Unexpected R8 construction module")
    check = data["checks"]["V2_otdus_zero_identity_all_positions"]
    pairs = check["per_position"]
    if check["ok"] is not True or set(pairs) != {str(i) for i in range(15)}:
        raise ValueError("Incomplete or unsuccessful R8 V2 check")
    for k, v in pairs.items():
        if v["bit_identical"] is not True or v["max_abs"] != 0.0:
            raise ValueError(f"Unexpected logit difference at position {k}")
    print("Archived R8 V2, one insertion at a time: 15/15 equal, max absolute logit difference 0.")
