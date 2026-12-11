#!/usr/bin/env python3
"""Check whether a usable Quantum Inspire login is saved. Used by ./main and ./chat_server.

Quantum Inspire has no API token; `qi login` saves OAuth access and refresh
tokens in ~/.quantuminspire/config.json. This check reads that file without
creating it and, if the access token has expired, asks the SDK to refresh it
(which also saves the refreshed tokens, the same way the SDK does on a job).

Exit codes:
  0  logged in (access token valid, or refreshed successfully)
  1  not logged in, login incomplete, or the saved login can no longer be refreshed
  2  could not tell (for example no network while refreshing); do not start a login
"""

import sys
import time
from pathlib import Path

CONFIG = Path.home() / ".quantuminspire" / "config.json"


def main():
    if not CONFIG.is_file():
        print("No Quantum Inspire login found.")
        return 1

    try:
        from qi2_shared.authentication import IdentityProvider, OauthDeviceSession
        from qi2_shared.settings import ApiSettings
    except ImportError as exc:
        print(f"Quantum Inspire packages are not installed in this environment ({exc}).")
        return 2

    try:
        settings = ApiSettings.model_validate_json(CONFIG.read_text())
        host = settings.default_host
        auth = settings.auths[host]
    except Exception:
        print("The saved Quantum Inspire login is incomplete.")
        return 1

    tokens = auth.tokens
    if tokens is None:
        print("Not logged in to Quantum Inspire.")
        return 1

    if tokens.access_expires_at > time.time() + 60:
        return 0

    try:
        session = OauthDeviceSession(host, settings, IdentityProvider(auth.well_known_endpoint))
        session.refresh()
    except Exception as exc:
        if type(exc).__name__ == "AuthorisationError":
            print("The saved Quantum Inspire login has expired.")
            return 1
        print(f"Could not refresh the Quantum Inspire login ({type(exc).__name__}).")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
