"""Optional local credential-file support; no credentials are bundled."""
import os
from pathlib import Path
import shlex


def load_modal_credentials():
    """Prefer environment tokens, then an explicit file, then Modal's profile."""
    if os.environ.get("MODAL_TOKEN_ID") and os.environ.get("MODAL_TOKEN_SECRET"):
        return
    credential_file = os.environ.get("RIPPLE_MODAL_CREDENTIALS")
    if not credential_file:
        return  # Let Modal use its configured profile.
    parts = shlex.split(Path(credential_file).expanduser().read_text())
    try:
        values = {key: parts[parts.index(flag) + 1] for key, flag in
                  [("MODAL_TOKEN_ID", "--token-id"), ("MODAL_TOKEN_SECRET", "--token-secret")]}
    except (ValueError, IndexError) as error:
        raise ValueError("Credential file must contain --token-id and --token-secret") from error
    os.environ.update(values)
