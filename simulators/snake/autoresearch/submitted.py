"""Print `RUN SHA256` of a session's last submission after checking its package still hashes to what was
submitted. Usage: submitted.py RESEARCH_DIR (the backend root holding ledger.json and jobs/)."""
import hashlib
import json
from pathlib import Path
import sys

root = Path(sys.argv[1])
last = json.loads((root / 'ledger.json').read_text())['submissions'][-1]
package = root / 'jobs' / last['name'] / 'package'
files = {p.relative_to(package).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
         for p in sorted(package.rglob('*')) if p.is_file()}
digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
if digest != last['package_sha256']:
    raise SystemExit(f'package {last["name"]} hashes to {digest}, submitted as {last["package_sha256"]}')
print(last['name'], digest)
