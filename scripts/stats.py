"""Affiche les totaux du jour (UTC) du chatbot : niveaux, tokens, coût estimé.

Usage :
    .venv/bin/python scripts/stats.py [--day AAAA-MM-JJ]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings
from app.observability import QueryLog


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--day", help="jour au format AAAA-MM-JJ (défaut : aujourd'hui, UTC)")
    args = parser.parse_args()

    settings = get_settings()
    log = QueryLog(settings.cache_db)
    stats = log.today_stats(args.day)
    print(f"Jour {stats['day']} — {stats['requests']} requêtes, "
          f"coût estimé {stats['cost_eur']:.4f} EUR")
    print(f"  tokens : {stats['prompt_tokens']} en entrée "
          f"(dont {stats['cached_tokens']} lus en cache), "
          f"{stats['completion_tokens']} en sortie")
    for level, s in sorted(stats["by_level"].items()):
        print(f"  niveau {level:>5} : {s['requests']:3d} req. | "
              f"{s['prompt_tokens']:7d} tok. entrée "
              f"({s['cached_tokens']:7d} cachés) | "
              f"{s['completion_tokens']:6d} tok. sortie | "
              f"{s['cost_eur']:.4f} EUR")
    log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
