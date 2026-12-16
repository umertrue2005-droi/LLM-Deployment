"""Container entrypoint: start the Prometheus metrics endpoint, then Streamlit, in one process.

Streamlit only executes app.py when a browser session opens, so starting the metrics server here makes
/metrics available (and scrapeable) from container start. app.py reuses the same `metrics` module.
"""
import sys

from streamlit.web import cli as stcli

import metrics

if __name__ == "__main__":
    metrics.start_metrics_server()
    sys.argv = ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0",
                "--server.headless=true", "--browser.gatherUsageStats=false"]
    sys.exit(stcli.main())
