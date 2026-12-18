from pathlib import Path
import os
import shutil
REPO = Path(__file__).resolve().parents[2]
PACKAGE = REPO / "src/worldwalker_harness"
CONFIGS = REPO / "configs"
THIRD_PARTY = REPO / "third_party"
WEB = REPO / "web"
SERVING = REPO / "serving"
DEPLOY = REPO / "deploy/dlc"
DATA_ROOT = Path(os.environ.get("WORLDWALKER_DATA_ROOT", "/opt/worldwalker"))
RUNTIME_ROOT = Path(os.environ.get("WORLDWALKER_RUNTIME", str(DATA_ROOT / "runtime")))
ASSETS_ROOT = DATA_ROOT / "assets"
VLN_DATA = Path(os.environ.get("WORLDWALKER_VLN_DATA", ASSETS_ROOT / "data")).expanduser().resolve()
ARTIFACTS = DATA_ROOT / "artifacts"
LOGS = DATA_ROOT / "logs"
WORKSPACE = DATA_ROOT / "workspace"


def search_tool(name):
    if name not in {'rg', 'fd'}:
        raise ValueError('unsupported search executable')
    directory = os.environ.get('WORLDWALKER_SEARCH_BIN')
    candidate = str(Path(directory).expanduser() / name) if directory else shutil.which(name)
    if not candidate or not Path(candidate).is_file() or not os.access(candidate, os.X_OK):
        raise FileNotFoundError(f'Install {name} on PATH or set WORLDWALKER_SEARCH_BIN')
    return Path(candidate).resolve()
