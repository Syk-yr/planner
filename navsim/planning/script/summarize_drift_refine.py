"""Summarize the per-scene diagnostics written by unified Drift caching."""
import argparse
from collections import Counter
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('cache_path', type=Path)
    args = parser.parse_args()
    if not args.cache_path.is_dir():
        parser.error(f'Cache directory does not exist: {args.cache_path}')
    counts = Counter()
    buckets = {name: Counter() for name in ('0-0.5', '0.5-2', '2-5', '>=5')}
    seen = 0
    for path in args.cache_path.glob('*/*/drift_refine_diagnostics.json'):
        seen += 1
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
            if not isinstance(data, dict) or data.get('available') is False:
                counts['unavailable'] += 1
                continue
            speed = data['initial_speed_mps']
            name = '0-0.5' if speed < .5 else '0.5-2' if speed < 2 else '2-5' if speed < 5 else '>=5'
            counts['scenes'] += 1
            buckets[name]['scenes'] += 1
            if data['selected_pool']:
                counts['scenes_with_pool'] += 1
                buckets[name]['scenes_with_pool'] += 1
            for key, value in data.items():
                if key.endswith('_failed') or key.endswith('_count') or key in ('selected_pool', 'pool_score_rejected', 'diversity_or_capacity_rejected'):
                    counts[key] += value
        except (ValueError, OSError, KeyError, TypeError):
            counts['unreadable'] += 1
    if not seen:
        parser.error('No drift_refine_diagnostics.json files found')
    print(json.dumps({'counts': counts, 'initial_speed_mps': buckets,
                      'note': 'Rejection counts overlap; no safety guarantee.'}, indent=2))


if __name__ == '__main__':
    main()
