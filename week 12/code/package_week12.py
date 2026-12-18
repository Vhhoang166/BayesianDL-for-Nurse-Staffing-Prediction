#!/usr/bin/env python3
"""Package the current report, immutable results and explicit rerun dependencies.

Standard library only. No fitting, selection, evaluation or recalibration occurs.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import sys
from zipfile import ZipFile,ZIP_DEFLATED
sys.dont_write_bytecode=True
from layout_support import remap,frozen_files_match

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''):h.update(block)
    return h.hexdigest()

def inventory(root):
    root=Path(root)
    files={}
    def add(relative):
        path=root/relative
        if not path.is_file():raise FileNotFoundError(f'Missing delivery dependency: {relative}')
        files[str(relative)]=path
    for folder in ['code','documents','visualizations']:
        for path in sorted((root/'week 12'/folder).rglob('*')):
            if path.is_file() and '__pycache__' not in path.parts and path.name!='.DS_Store' and path.name not in ['delivery_manifest.json','delivery_checks.json']:
                add(path.relative_to(root))
    if (root/'week 12/README.md').is_file():add('week 12/README.md')
    protocol=json.loads((root/'week 12/visualizations/audit/protocol.json').read_text())
    if not frozen_files_match(root,protocol['method_hashes'],root/'week 12/code'):
        raise ValueError('Current method does not match the original freeze or recorded layout migration')
    if not frozen_files_match(root,protocol['prior_week_hashes']):
        raise ValueError('Prior-week dependency changed beyond the recorded layout migration')
    for relative in protocol['prior_week_hashes']:add(remap(root,relative))
    for relative in protocol['data_hashes']:add(relative)
    for relative in ['week 10/code/build_week10_reports.py',
                     'week 9/visualizations/rolling_origin_2024/similarity_matrices/cna_jul_sep_2024_composite.npy',
                     'week 9/visualizations/rolling_origin_2024/cluster_assignments_candidates.csv',
                     '.project-layout/migration.json','.project-layout/original_text_files.zip','.project-layout/README.md']:
        add(relative)
    for path in (root/'week 11/code').glob('layout_support.py'):add(path.relative_to(root))
    return files

GUIDE='''# Week 12 reviewed delivery

Open `week 12/documents/week12_main_report.pdf` or the matching standalone HTML first.
The appendix is a separate, self-contained HTML document. Neither needs working links
to other files in Box. `archives/` from the working repository is intentionally not
included: those ZIPs are old, unchanged snapshots, not this delivery.

## What is included

- Current Week 12 code, configuration, reports, figures and saved research outputs.
- The original experiment protocol, point freeze and modelling audit, unchanged.
- The current reporting audit and a separate delivery file inventory.
- `.project-layout/`: the actual migration record and original pre-move text copies.
- The four raw Florida 2024 quarterly CSVs used by the study, unchanged.
- The Week 11 files protected by the original protocol, including the local baseline
  selections and saved forecasts; these are dependencies, not new Week 12 results.
- The Week 9 matrix/assignments inspected during preparation, and the Week 10 HTML
  renderer used by the report builder. Other weeks/data are not needed for Week 12.

The migration record is a repository-wide historical inventory, not the list of
files in this ZIP. The current ZIP inventory is
`week 12/visualizations/audit/delivery_manifest.json`.

## 1. Verify the unpacked files (no third-party packages needed)

From the folder containing `week 12`, `dataset` and `.project-layout`:

    python3 "week 12/code/verify_week12_delivery.py" --root .

This verifies actual SHA-256 hashes, the original data/method/peer-choice/model locks,
and every explicitly included dependency. The original audit hashes are not replaced
with current hashes. Layout-only source changes are checked through the included
migration record. Later unrecorded method edits fail the checks.

## 2. Recheck the saved science and reviewed report (no fitting)

Use Python 3.13 with the pinned scientific packages in
`week 12/code/requirements-week12.txt`. Create your own environment, for example:

    python3.13 -m venv .venv
    .venv/bin/python -m pip install -r "week 12/code/requirements-week12.txt"
    .venv/bin/python "week 12/code/validate_week12.py" --source-root .

The validator recomputes clustering checks, candidate scores, sampled forecast paths,
point and interval metrics, gate diagnostics and report checks from saved inputs.
It writes `review_validation_checks.json`, not the original modelling audit.
No previous Week 11 experiment or statsmodels installation is needed for these
Week 12 checks. Trusted joblib objects require compatible scientific packages.

## 3. Rebuild reporting only

    .venv/bin/python "week 12/code/week12_plots.py" "week 12/visualizations" --review-only
    .venv/bin/python "week 12/code/build_week12_reports.py" --source-root .

PDF export also needs Node.js, Playwright and Chrome/Chromium. Install Playwright in
a separate environment (not required for numerical checks), then make it available
to Node via NODE_PATH. `WEEK12_CHROME` can point to your own browser executable:

    node "week 12/code/export_week12_pdf.cjs" "week 12/documents/week12_main_report.html"

The supplied PDF is already exported; browser dependencies are needed only to rebuild it.
The byte-for-byte manifest describes the delivered files. Rebuilding a report or audit
changes those bytes; create a new delivery manifest if you intentionally do that.

## 4. Optional new experiment in a separate output folder

The saved run is complete; do not overwrite it. A rerun fits new models and is not
a new confirmatory experiment. Keep the original `--source-root` for historical inputs
and use a new output directory consistently:

    .venv/bin/python "week 12/code/run_week12.py" prepare --source-root . --output-root ./rerun
    .venv/bin/python "week 12/code/run_week12.py" select --source-root . --output-root ./rerun
    .venv/bin/python "week 12/code/run_week12.py" evaluate --source-root . --output-root ./rerun
    .venv/bin/python "week 12/code/run_week12.py" intervals --source-root . --output-root ./rerun

The prepare phase rebuilds 686-facility DTW distances and is the slow part. Seed,
configuration and source hashes are fixed in each new run's own records. This package
does not claim an untouched quarter or a clean Git commit; the original dirty-worktree
status remains visible. Results use a retrospective daily-data-availability assumption.
'''

def build(root,output):
    root=Path(root).resolve();output=Path(output).resolve()
    files=inventory(root)
    manifest=dict(created_utc=datetime.now(timezone.utc).isoformat(),role='Current reviewed Week 12 delivery; no numerical experiment rerun',
                  layout='week N/code, documents, visualizations; shared raw data in root dataset',
                  original_protocol_sha256=digest(root/'week 12/visualizations/audit/protocol.json'),
                  original_freeze_sha256=digest(root/'week 12/visualizations/audit/point_setup_frozen.json'),
                  original_modelling_audit_sha256=digest(root/'week 12/visualizations/audit/validation_checks.json'),
                  files={name:dict(sha256=digest(path),bytes=path.stat().st_size) for name,path in sorted(files.items())},
                  guide_sha256=hashlib.sha256(GUIDE.encode()).hexdigest(),
                  exclusions='Original delivery ZIPs, unrelated weeks/data, caches and .git. The manifest itself is not self-hashed.')
    audit=root/'week 12/visualizations/audit/delivery_manifest.json'
    audit.write_text(json.dumps(manifest,indent=2)+'\n')
    output.parent.mkdir(parents=True,exist_ok=True)
    with ZipFile(output,'w',ZIP_DEFLATED,compresslevel=6) as z:
        for name,path in sorted(files.items()):z.write(path,name)
        z.write(audit,str(audit.relative_to(root)))
        z.writestr('READ_ME_FIRST.md',GUIDE)
    print(json.dumps(dict(package=str(output),sha256=digest(output),files=len(files)+2,bytes=output.stat().st_size)))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2]);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();build(a.root,a.output)
