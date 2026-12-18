"""Download the raw inputs for the Week 14 statewide study into dataset/.

PBJ daily nurse staffing is fetched from the CMS data API, Florida rows only,
one quarter at a time. Provider Information comes from the CMS Provider Data
Catalog archive snapshot unpublished on 2025-09-24 (September 2025 release).

Examples (run from the project root):
    python3 "week 14/code/fetch_data.py" --quarters 2025Q4
    python3 "week 14/code/fetch_data.py" --provider-info
"""
import argparse
import hashlib
import io
import json
import subprocess
import time
import urllib.parse
import zipfile
from pathlib import Path

import pandas as pd

# CMS data API dataset ids for "Payroll Based Journal Daily Nurse Staffing",
# taken from https://data.cms.gov/data.json on 2026-11-27.
PBJ_API = {
    '2025Q1': '68c1e519-20b6-46f0-91af-407e35a4cf9d',
    '2025Q2': 'a4227149-1ed3-41a5-adca-eaa98ea694e5',
    '2025Q3': '2a3e7c33-817d-49cb-8b24-2c26ba5fd520',
    '2025Q4': 'bde06106-736e-4ac3-9406-c153fd4bc414',
    '2026Q1': '6e5d5e28-66fd-41bc-a36c-db54dcbffd3e',
    '2026Q2': 'e94f581f-9328-48e4-8ebc-52e3748d2a1c',
}
PROVIDER_ZIP = ('https://data.cms.gov/provider-data/sites/default/files/dataset-archives/'
                'theme/nursing-homes/nursing-homes_2025-09-24.zip')
PROVIDER_MEMBER = 'NH_ProviderInfo_Sep2025.csv'
PAGE = 5000


def get(url, timeout=180):
    # curl uses the system certificate store; python.org builds on macOS often lack one.
    for attempt in range(4):
        # The Provider Data Catalog file host rejects custom user agents (HTTP 403).
        r = subprocess.run(['curl', '-sSfL', '-m', str(timeout), url], capture_output=True)
        if r.returncode == 0:
            return r.stdout
        if attempt == 3:
            raise RuntimeError(f'curl failed for {url}: {r.stderr.decode(errors="ignore")}')
        time.sleep(5 * (attempt + 1))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch_pbj(root, quarter, state):
    base = f'https://data.cms.gov/data-api/v1/dataset/{PBJ_API[quarter]}/data'
    flt = {'filter[STATE]': state}
    expected = json.loads(get(base + '/stats?' + urllib.parse.urlencode(flt)))['found_rows']
    rows, offset = [], 0
    while True:
        page = json.loads(get(base + '?' + urllib.parse.urlencode({**flt, 'size': PAGE, 'offset': offset})))
        rows += page
        if len(page) < PAGE:
            break
        offset += PAGE
    assert len(rows) == expected, (quarter, len(rows), expected)
    out = root / f'dataset/pbj_{state.lower()}_{quarter.lower()}.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    return {'quarter': quarter, 'rows': len(rows), 'file': str(out.relative_to(root)), 'sha256': sha(out)}


def fetch_provider_info(root):
    archive = zipfile.ZipFile(io.BytesIO(get(PROVIDER_ZIP, timeout=600)))
    out = root / 'dataset/provider_info_2025-09-24.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(archive.read(PROVIDER_MEMBER))
    return {'source': PROVIDER_ZIP, 'member': PROVIDER_MEMBER,
            'file': str(out.relative_to(root)), 'sha256': sha(out)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='.')
    ap.add_argument('--quarters', nargs='*', default=[], choices=sorted(PBJ_API))
    ap.add_argument('--state', default='FL')
    ap.add_argument('--provider-info', action='store_true')
    a = ap.parse_args()
    root = Path(a.root).resolve()
    log_path = root / 'week 14/visualizations/data_checks/download_log.json'
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log = json.loads(log_path.read_text()) if log_path.exists() else {}
    for q in a.quarters:
        log[f'pbj_{q}'] = {**fetch_pbj(root, q, a.state), 'downloaded': time.strftime('%Y-%m-%d')}
        print(log[f'pbj_{q}'])
    if a.provider_info:
        log['provider_info'] = {**fetch_provider_info(root), 'downloaded': time.strftime('%Y-%m-%d')}
        print(log['provider_info'])
    log_path.write_text(json.dumps(log, indent=2) + '\n')


if __name__ == '__main__':
    main()
