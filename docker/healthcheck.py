"""Docker HEALTHCHECK: ask the running service whether it is healthy."""

import os
import sys
import urllib.request

service = os.environ.get("MANUSCRIPT_SERVICE", "api")
if service == "ui":
    url = f"http://127.0.0.1:{os.environ.get('PORT', '8501')}/_stcore/health"
else:
    url = f"http://127.0.0.1:{os.environ.get('PORT', '8000')}/health"

try:
    with urllib.request.urlopen(url, timeout=4) as response:
        sys.exit(0 if response.status == 200 else 1)
except Exception as exc:  # noqa: BLE001 - any failure means unhealthy
    print(f"{url}: {exc}", file=sys.stderr)
    sys.exit(1)
