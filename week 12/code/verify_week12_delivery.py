#!/usr/bin/env python3
"""Verify the current unpacked delivery without scientific dependencies."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import sys
sys.dont_write_bytecode=True
from layout_support import frozen_files_match,remap

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1048576),b''):h.update(block)
    return h.hexdigest()

def verify(root,record=None):
    root=Path(root).resolve();out=root/'week 12/visualizations'
    delivery=json.loads((out/'audit/delivery_manifest.json').read_text());checks=[]
    def check(name,value):
        checks.append(dict(check=name,passed=bool(value)))
        if not value:raise AssertionError(name)
    for name,entry in delivery['files'].items():
        path=root/name
        check('file:'+name,path.is_file() and path.stat().st_size==entry['bytes'] and sha(path)==entry['sha256'])
    guide=root/'READ_ME_FIRST.md'
    check('standalone_delivery_guide',guide.is_file() and sha(guide)==delivery['guide_sha256'])
    protocol=json.loads((out/'audit/protocol.json').read_text());lock=json.loads((out/'audit/point_setup_frozen.json').read_text())
    for name,key in [('protocol.json','original_protocol_sha256'),('point_setup_frozen.json','original_freeze_sha256'),('validation_checks.json','original_modelling_audit_sha256')]:
        check('original_audit:'+name,sha(out/'audit'/name)==delivery[key])
    check('original_method_and_explicit_layout_change',frozen_files_match(root,protocol['method_hashes'],root/'week 12/code'))
    check('original_previous_week_hashes',frozen_files_match(root,protocol['prior_week_hashes']))
    check('original_raw_data_hashes',frozen_files_match(root,protocol['data_hashes']))
    check('original_peer_and_feature_selection',sha(out/'selection/selected.json')==lock['selected_sha256'])
    for name,value in lock['model_hashes'].items():check('frozen_model:'+name,sha(out/'models'/name)==value)
    cfg=remap(root,protocol['config'])
    for name in ['cohort','baseline_selections']:check('dependency:'+name,(root/cfg[name]).is_file())
    check('rejects_unrecorded_method_hash',not frozen_files_match(root,{'run_week12.py':'0'*64},root/'week 12/code'))
    result=dict(checked_utc=datetime.now(timezone.utc).isoformat(),all_passed=True,files_verified=len(delivery['files']),checks=checks)
    if record:Path(record).write_text(json.dumps(result,indent=2)+'\n')
    print(f'Passed {len(checks)} delivery checks; {len(delivery["files"])} files verified; original scientific locks preserved.')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[2]);p.add_argument('--record',type=Path)
    a=p.parse_args();verify(a.root,a.record)
