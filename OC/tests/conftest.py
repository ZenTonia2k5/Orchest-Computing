"""
Test-session credentials: every run creates its own throw-away cluster CA in a temporary
folder, so the tests never depend on certificates kept in the repository (or on a date when
those would expire) and never touch the developer's real OC/certs.
"""

import atexit
import os
import shutil
import sys
import tempfile

_OC_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _OC_ROOT not in sys.path:
    sys.path.insert(0, _OC_ROOT)

# Must be set before orchest.network.transport is imported (it reads it once).
_TEST_CERTS_DIR = tempfile.mkdtemp(prefix="orchest-test-certs-")
os.environ["ORCHEST_CERTS_DIR"] = _TEST_CERTS_DIR
atexit.register(shutil.rmtree, _TEST_CERTS_DIR, True)

from orchest.network import pki  # noqa: E402

pki.create_cluster(_TEST_CERTS_DIR, node_name="pytest-host", force=True)
