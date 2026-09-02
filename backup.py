#!/usr/bin/env python3
"""
backup.py — Snapshot events.jsonl + face watchlist to backups/<timestamp>/
Run manually or schedule with cron / Windows Task Scheduler.

Usage:
    python backup.py
    python backup.py --output my_backups/

Schedule every 10 minutes (Linux cron):
    */10 * * * * cd /app && python backup.py >> backups/backup.log 2>&1
"""
import argparse
import datetime
import logging
import os
import shutil
import sys

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
log = logging.getLogger("backup")

# Files / directories to back up
BACKUP_SOURCES = [
    # (source_path, destination_name_inside_backup_dir)
    ("output/events.jsonl",                              "events.jsonl"),
    ("modules/face_recognition/watchlist",               "watchlist"),
    ("modules/face_recognition/outputs",                 "face_outputs"),
    ("output/alert_system/alerts.json",                  "alerts.json"),
    ("output/alert_system/summary.json",                 "summary.json"),
]


def do_backup(backup_root: str) -> str:
    ts   = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    dest = os.path.join(backup_root, f"backup_{ts}")
    os.makedirs(dest, exist_ok=True)

    copied = 0
    skipped = 0

    for src, name in BACKUP_SOURCES:
        if not os.path.exists(src):
            log.info("  SKIP  %s (not found)", src)
            skipped += 1
            continue
        dst = os.path.join(dest, name)
        try:
            if os.path.isdir(src):
                shutil.copytree(src, dst)
            else:
                shutil.copy2(src, dst)
            log.info("  OK    %s → %s", src, dst)
            copied += 1
        except Exception as e:
            log.error("  FAIL  %s: %s", src, e)

    log.info("Backup complete: %d copied, %d skipped → %s", copied, skipped, dest)
    return dest


def main():
    parser = argparse.ArgumentParser(description="SIH Surveillance backup tool")
    parser.add_argument(
        "--output", default="backups",
        help="Root directory for backup folders (default: backups/)"
    )
    args = parser.parse_args()

    # Resolve path relative to this script's directory
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.output)
    os.makedirs(root, exist_ok=True)

    dest = do_backup(root)
    print(f"Backup saved to: {dest}")


if __name__ == "__main__":
    main()
