"""Generates monitoring/grafana/dashboards/llm-dashboard.json (run after editing panels)."""
import json
from pathlib import Path

DS = {"type": "prometheus", "uid": "prometheus"}
# Fixed categorical order (dark-theme steps) and reserved status colours
BLUE, ORANGE, AQUA, YELLOW = "#338ced", "#e76624", "#00a888", "#d28e05"
GOOD, CRITICAL = "#0aac23", "#dc3c3d"

panels, _id = [], 0


def nid():
    global _id
    _id += 1
    return _id


def row(title, y):
    panels.append({"type": "row", "title": title, "id": nid(), "collapsed": False,
                   "gridPos": {"h": 1, "w": 24, "x": 0, "y": y}})


def target(expr, legend="", ref="A", instant=False):
    return {"datasource": DS, "expr": expr, "legendFormat": legend, "refId": ref, "instant": instant}


def stat(title, expr, x, y, w=4, h=4, unit="none", mappings=None, thresholds=None, desc="", legend=""):
    panels.append({
        "type": "stat", "title": title, "description": desc, "id": nid(), "datasource": DS,
        "gridPos": {"h": h, "w": w, "x": x, "y": y},
        "targets": [target(expr, legend)],
        "options": {"colorMode": "background", "graphMode": "none", "textMode": "value_and_name" if legend else "value",
                    "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
                    "orientation": "horizontal", "justifyMode": "center"},
        "fieldConfig": {"defaults": {
            "unit": unit, "decimals": 2 if unit in ("s", "percentunit") else 0,
            "mappings": mappings or [],
            "thresholds": thresholds or {"mode": "absolute", "steps": [{"color": "#2b2b2b", "value": None}]},
            "color": {"mode": "thresholds"}}, "overrides": []},
    })


def ts(title, targets, x, y, w=12, h=8, unit="none", colors=None, desc="", stack=False):
    overrides = [{"matcher": {"id": "byName", "options": name},
                  "properties": [{"id": "color", "value": {"mode": "fixed", "fixedColor": c}}]}
                 for name, c in (colors or {}).items()]
    panels.append({
        "type": "timeseries", "title": title, "description": desc, "id": nid(), "datasource": DS,
        "gridPos": {"h": h, "w": w, "x": x, "y": y},
        "targets": [target(e, lg, chr(65 + i)) for i, (e, lg) in enumerate(targets)],
        "options": {"legend": {"displayMode": "list", "placement": "bottom", "showLegend": True},
                    "tooltip": {"mode": "multi", "sort": "desc"}},
        "fieldConfig": {"defaults": {
            "unit": unit, "min": 0, "color": {"mode": "palette-classic"},
            "custom": {"lineWidth": 2, "fillOpacity": 10 if stack else 0, "showPoints": "never",
                       "pointSize": 8, "spanNulls": True, "axisSoftMin": 0,
                       "stacking": {"mode": "normal" if stack else "none"},
                       "gradientMode": "none", "drawStyle": "line"}},
            "overrides": overrides},
    })


UPDOWN = [{"type": "value", "options": {"0": {"text": "✖ DOWN", "color": CRITICAL},
                                        "1": {"text": "✔ UP", "color": GOOD}}}]
UPDOWN_TH = {"mode": "absolute", "steps": [{"color": CRITICAL, "value": None}, {"color": GOOD, "value": 1}]}

# ------------------------------------------------------------------ application health
row("Application health", 0)
services = [("Streamlit GUI", "streamlit"), ("MLflow tracking", "mlflow"), ("Model serving", "mlflow-serving"),
            ("ChromaDB", "chromadb"), ("Grafana", "grafana")]
for i, (name, svc) in enumerate(services):
    stat(name, f'max(probe_success{{job="health-probes",service="{svc}"}})', x=i * 4, y=1,
         mappings=UPDOWN, thresholds=UPDOWN_TH, desc=f"HTTP health probe of {svc} via blackbox exporter")
stat("Qwen model loaded", 'max(llm_model_loaded{job="model-serving"}) or vector(0)', x=20, y=1,
     mappings=UPDOWN, thresholds=UPDOWN_TH, desc="1 when the MLflow-served model has finished loading")

stat("Queries (last 1h)", 'sum(increase(rag_queries_total[1h])) or vector(0)', x=0, y=5, w=6)
stat("Refusal rate (1h)", 'sum(increase(rag_queries_total{status="refused"}[1h])) / '
     'clamp_min(sum(increase(rag_queries_total[1h])), 1)', x=6, y=5, w=6, unit="percentunit",
     desc="Share of questions answered with a refusal (not covered by the PDF)")
stat("Errors (1h)", 'sum(increase(rag_queries_total{status="error"}[1h])) or vector(0)', x=12, y=5, w=6,
     thresholds={"mode": "absolute", "steps": [{"color": "#2b2b2b", "value": None}, {"color": CRITICAL, "value": 1}]})
stat("Chunks indexed in ChromaDB", 'max(rag_documents_indexed)', x=18, y=5, w=6)

ts("Probe latency by service", [('probe_duration_seconds{job="health-probes"}', "{{service}}")],
   x=0, y=9, w=24, h=7, unit="s")

# ------------------------------------------------------------------ model serving
row("Model serving (Qwen 1.5B via MLflow)", 16)
ts("Inference latency", [
    ('histogram_quantile(0.5, sum by (le) (rate(llm_inference_latency_seconds_bucket[5m])))', "p50"),
    ('histogram_quantile(0.95, sum by (le) (rate(llm_inference_latency_seconds_bucket[5m])))', "p95")],
   x=0, y=17, unit="s", colors={"p50": BLUE, "p95": ORANGE})
ts("Generation throughput", [('llm_tokens_per_second{job="model-serving"}', "tokens / s (last request)")],
   x=12, y=17, unit="none", colors={"tokens / s (last request)": AQUA})
ts("Inference requests per minute", [
    ('sum by (status) (rate(llm_inference_requests_total[5m])) * 60', "{{status}}")],
   x=0, y=25, unit="none", colors={"success": BLUE, "error": CRITICAL})
ts("Model server memory (RSS)", [('process_resident_memory_bytes{job="model-serving"}', "mlflow-serving")],
   x=12, y=25, unit="bytes", colors={"mlflow-serving": BLUE})

# ------------------------------------------------------------------ RAG application
row("RAG application (Streamlit)", 33)
ts("Queries per minute by outcome", [('sum by (status) (rate(rag_queries_total[5m])) * 60', "{{status}}")],
   x=0, y=34, unit="none", colors={"answered": BLUE, "refused": ORANGE, "error": CRITICAL})
ts("End-to-end query latency", [
    ('histogram_quantile(0.5, sum by (le) (rate(rag_query_latency_seconds_bucket[5m])))', "p50"),
    ('histogram_quantile(0.95, sum by (le) (rate(rag_query_latency_seconds_bucket[5m])))', "p95")],
   x=12, y=34, unit="s", colors={"p50": BLUE, "p95": ORANGE})
ts("Retrieval latency (embedding + ChromaDB)", [
    ('histogram_quantile(0.95, sum by (le) (rate(rag_retrieval_latency_seconds_bucket[5m])))', "p95")],
   x=0, y=42, unit="s", colors={"p95": ORANGE})
ts("Top chunk similarity (last query)", [('rag_last_top_similarity', "similarity")],
   x=12, y=42, unit="none", colors={"similarity": AQUA})

# ------------------------------------------------------------------ MLflow tracking
row("MLflow tracking server", 50)
ts("Tracking server requests per second", [
    ('sum by (status) (rate(mlflow_http_request_total[5m]))', "HTTP {{status}}")],
   x=0, y=51, w=24, h=7, unit="reqps")

dashboard = {
    "uid": "llm-deployment", "title": "LLM Deployment - Qwen RAG", "tags": ["llm", "mlflow", "rag"],
    "timezone": "browser", "schemaVersion": 39, "version": 1, "refresh": "15s",
    "time": {"from": "now-1h", "to": "now"}, "editable": True, "panels": panels,
    "annotations": {"list": []}, "templating": {"list": []},
}

out = Path(__file__).parent / "dashboards" / "llm-dashboard.json"
out.write_text(json.dumps(dashboard, indent=2), encoding="utf-8")
print(f"wrote {out} with {len(panels)} panels")
