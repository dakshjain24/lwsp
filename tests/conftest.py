import os

import pytest

# A test that forgets to fake a provider must fail, not rent a machine on your account. Set before the SDKs load.
for name in [name for name in os.environ if name.startswith(("MODAL_", "DAYTONA_"))]:
    del os.environ[name]
os.environ |= {
    "MODAL_CONFIG_PATH": os.devnull,
    "MODAL_SERVER_URL": "http://127.0.0.1:9",
    "DAYTONA_API_URL": "http://127.0.0.1:9",
    "_TYPER_FORCE_DISABLE_TERMINAL": "1",  # GitHub otherwise gets coloured output, which splits up the words tests look for
}


@pytest.fixture(autouse=True)
def _own_folders(tmp_path_factory, monkeypatch):
    """Keep tests away from the real ~/.config/lwsp, from an lwsp.toml in this folder, and from building a wheel."""
    monkeypatch.setenv("LWSP_CONFIG_DIR", str(tmp_path_factory.mktemp("lwsp-config")))
    monkeypatch.chdir(tmp_path_factory.mktemp("cwd"))
    monkeypatch.setattr("lwsp.compute.bootstrap.source_wheel", lambda: None)
