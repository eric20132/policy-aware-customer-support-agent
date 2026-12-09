"""Inspect pending orders in the configured tau2 retail fixture database."""

import json
import os
from pathlib import Path

from dotenv import load_dotenv


def main():
    project_root = Path(__file__).resolve().parents[1]
    load_dotenv(project_root / ".env")

    # Match the submodule data root used by the retail environment.
    # Resolve relative overrides against the project root, not the caller's cwd.
    data_root = Path(os.getenv(
        "TAU2_DATA_DIR", str(project_root / "external" / "tau2-bench" / "data")
    ))
    if not data_root.is_absolute():
        data_root = project_root / data_root
    db_path = data_root / "tau2" / "domains" / "retail" / "db.json"
    if not db_path.is_file():
        raise FileNotFoundError(
            f"Retail database not found: {db_path}. "
            "Run git submodule update --init --recursive and check TAU2_DATA_DIR."
        )

    db = json.loads(db_path.read_text(encoding="utf-8"))
    pending_orders = [
        order for order in db["orders"].values()
        if order["status"] == "pending"
    ]
    print(f"Total pending orders: {len(pending_orders)}")
    for order in pending_orders[:10]:
        print(
            "Order ID:", order["order_id"],
            "| User ID:", order["user_id"],
            "| Status:", order["status"],
        )


if __name__ == "__main__":
    main()
