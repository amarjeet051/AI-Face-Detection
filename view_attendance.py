"""
=============================================================================
  view_attendance.py  –  Pretty-print the attendance CSV in the terminal
  
  Usage:
      python view_attendance.py
      python view_attendance.py --date 2025-01-15
      python view_attendance.py --name "Alice"
=============================================================================
"""

import csv
import os
import argparse
from datetime import datetime

ATTENDANCE_FILE = "attendance.csv"


def read_records(filepath: str) -> list[dict]:
    if not os.path.isfile(filepath):
        return []
    with open(filepath, newline="") as f:
        reader = csv.DictReader(f)
        return list(reader)


def print_table(records: list[dict]) -> None:
    if not records:
        print("  (no records found)")
        return

    # Column widths
    col_name = max(len(r["Name"]) for r in records)
    col_date = 12
    col_time = 10

    sep  = "+" + "-" * (col_name + 2) + "+" + "-" * (col_date + 2) + "+" + "-" * (col_time + 2) + "+"
    hdr  = f"| {'Name':<{col_name}} | {'Date':<{col_date}} | {'Time':<{col_time}} |"

    print(sep)
    print(hdr)
    print(sep)
    for r in records:
        print(f"| {r['Name']:<{col_name}} | {r['Date']:<{col_date}} | {r['Time']:<{col_time}} |")
    print(sep)
    print(f"  Total: {len(records)} record(s)")


def main():
    parser = argparse.ArgumentParser(description="View attendance records.")
    parser.add_argument("--date", default=None, help="Filter by date (YYYY-MM-DD)")
    parser.add_argument("--name", default=None, help="Filter by name (case-insensitive)")
    args = parser.parse_args()

    records = read_records(ATTENDANCE_FILE)

    if args.date:
        records = [r for r in records if r["Date"] == args.date]
    if args.name:
        records = [r for r in records if r["Name"].lower() == args.name.lower()]

    print(f"\n  Attendance Log  –  {ATTENDANCE_FILE}")
    if args.date:
        print(f"  Filter: date = {args.date}")
    if args.name:
        print(f"  Filter: name = {args.name}")
    print()
    print_table(records)
    print()


if __name__ == "__main__":
    main()
