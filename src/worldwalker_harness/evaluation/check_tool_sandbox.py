"""Real kernel/tool preflight, required before strict evaluation episodes start."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

from worldwalker_harness.evaluation.workspace import new_workspace


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='vln-isolation-check-', dir='/tmp') as tmp:
        root = Path(tmp)
        work = root / 'workspace'
        new_workspace(root, work, isolation='workspace-public-https-v3')
        (work / '.runtime').mkdir()
        (work / '.runtime/secret').write_text('trusted-runtime-canary')
        sentinel = root / 'host-only-canary'
        sentinel.write_text('host-only-canary')
        output = root / 'receipt.json'
        env = dict(os.environ, VLN_BATCH_TOKEN='secret-must-not-enter-tool-jail',
                   PI_VLN_URL='http://127.0.0.1:5000')
        subprocess.run(['node',
                        str(Path(__file__).with_suffix('.mjs')), str(work), str(sentinel), str(output)],
                       env=env, check=True, timeout=240)
        receipt = json.loads(output.read_text())
        if receipt.get('passed') is not True:
            raise RuntimeError('sandbox acceptance failed')
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(receipt, indent=2) + '\n')
        print(json.dumps(receipt))


if __name__ == '__main__':
    main()
