from datetime import datetime, timezone
import json
from pathlib import Path
import uuid
from worldwalker_harness.evaluation.recovery import episode_directory

class RecoveryBackup:

    def __init__(self, root):
        self.root = Path(root).resolve()
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        self.directory = self.root / 'recovery-backups' / (stamp + '-' + uuid.uuid4().hex[:8])
        self.moves = []

    def move(self, path):
        path = Path(path)
        if not path.exists() and (not path.is_symlink()):
            return
        path = path.parent.resolve() / path.name
        if not path.parent.is_relative_to(self.root):
            raise ValueError('recovery path is outside its original artifact root')
        relative = path.relative_to(self.root)
        target = self.directory / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        path.rename(target)
        self.moves.append(dict(source=str(path), backup=str(target)))
        temporary = self.directory / 'receipt.json.tmp'
        temporary.write_text(json.dumps(dict(original_root=str(self.root), moves=self.moves), indent=2) + '\n')
        temporary.replace(self.directory / 'receipt.json')
        return target

def backup_retryable(run, rows, accepted, backup):
    for row in rows:
        directory = episode_directory(run, row)
        kept = accepted.get(row['logical_id'], {}).get('archive')
        kept = Path(kept).resolve() if kept else None
        for attempt in sorted(directory.glob('attempt-*')):
            if kept is not None and attempt.resolve() == kept:
                continue
            backup.move(attempt)
            backup.move(directory / ('.' + attempt.name + '.reserved'))
        for partial in sorted(directory.glob('.attempt-*.partial-*')):
            backup.move(partial)
        for diagnostics in sorted(directory.glob('.attempt-*.diagnostics')):
            backup.move(diagnostics)
        for reservation in sorted(directory.glob('.attempt-*.reserved')):
            attempt = directory / reservation.name[1:-len('.reserved')]
            if not attempt.exists():
                backup.move(reservation)
