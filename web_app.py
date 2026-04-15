#!/usr/bin/env python3
"""
Web interface for the Job Listings AI Agent — Railway deployment.

Routes
  GET  /                  Landing page (form + results)
  POST /scrape            Start a scrape job; returns {"job_id": "..."}
  GET  /stream/<job_id>   SSE stream of log lines + final result
  GET  /download/<job_id> CSV download of scraped jobs
"""

import csv
import io
import json
import os
import sys
import threading
import time
import uuid

import anthropic
from flask import Flask, Response, jsonify, render_template_string, request, stream_with_context

from job_agent import (
    detect_platform,
    fetch_ashby_jobs,
    fetch_greenhouse_jobs,
    fetch_lever_jobs,
    fetch_workable_jobs,
    scrape_generic_site,
)

app = Flask(__name__)

# ── Job store ──────────────────────────────────────────────────────────────────
# job_id -> {"status": "pending"|"running"|"done"|"error",
#            "log":    [str, ...],
#            "jobs":   [dict, ...],
#            "error":  str}
_store: dict[str, dict] = {}
_store_lock = threading.Lock()
_stdout_lock = threading.Lock()   # serialises stdout redirection


class _JobLogger:
    """Captures print() calls and appends lines to the job's log list."""

    def __init__(self, job_id: str):
        self._job_id = job_id

    def write(self, text: str) -> None:
        stripped = text.rstrip()
        if stripped:
            with _store_lock:
                entry = _store.get(self._job_id)
                if entry is not None:
                    entry["log"].append(stripped)

    def flush(self) -> None:
        pass


def _run_job(job_id: str, url: str) -> None:
    """Background worker — runs in a daemon thread."""
    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    original_stdout = sys.stdout

    with _stdout_lock:          # only one job redirects stdout at a time
        sys.stdout = _JobLogger(job_id)
        try:
            with _store_lock:
                _store[job_id]["status"] = "running"

            if not api_key:
                raise RuntimeError("ANTHROPIC_API_KEY environment variable is not set.")

            client = anthropic.Anthropic(api_key=api_key)
            platform, org_slug = detect_platform(url)
            print(f"Platform detected: {platform or 'generic'}")
            print()

            if platform == "ashby":
                jobs = fetch_ashby_jobs(org_slug, client)
            elif platform == "greenhouse":
                jobs = fetch_greenhouse_jobs(org_slug, client)
            elif platform == "lever":
                jobs = fetch_lever_jobs(org_slug, client)
            elif platform == "workable":
                jobs = fetch_workable_jobs(org_slug, client)
            else:
                jobs = scrape_generic_site(url, client)

            print(f"\n✓ Collected {len(jobs)} job{'s' if len(jobs) != 1 else ''}.")

            with _store_lock:
                _store[job_id]["jobs"]   = jobs
                _store[job_id]["status"] = "done"

        except Exception as exc:
            with _store_lock:
                _store[job_id]["status"] = "error"
                _store[job_id]["error"]  = str(exc)
            try:
                print(f"✗ Error: {exc}")
            except Exception:
                pass
        finally:
            sys.stdout = original_stdout


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.post("/scrape")
def start_scrape():
    body = request.get_json(force=True, silent=True) or {}
    url  = (body.get("url") or "").strip()
    if not url:
        return jsonify(error="URL is required"), 400
    if not url.startswith("http"):
        url = "https://" + url

    job_id = str(uuid.uuid4())
    with _store_lock:
        _store[job_id] = {"status": "pending", "log": [], "jobs": [], "error": ""}

    t = threading.Thread(target=_run_job, args=(job_id, url), daemon=True)
    t.start()
    return jsonify(job_id=job_id)


@app.get("/stream/<job_id>")
def stream(job_id: str):
    """Server-Sent Events stream for a running job."""
    if job_id not in _store:
        return Response("event: error_event\ndata: Job not found\n\n",
                        mimetype="text/event-stream")

    def generate():
        sent = 0
        while True:
            with _store_lock:
                entry  = _store.get(job_id)
                status = entry["status"] if entry else "error"
                log    = list(entry["log"]) if entry else []
                jobs   = entry["jobs"] if entry else []
                error  = entry["error"] if entry else "Unknown error"

            # Stream any new log lines
            for line in log[sent:]:
                yield f"event: log\ndata: {line}\n\n"
            sent = len(log)

            if status == "done":
                # Send jobs with descriptions truncated for display
                display_jobs = []
                for j in jobs:
                    d = dict(j)
                    d["description"] = (d.get("description") or "")[:400]
                    if len(j.get("description", "")) > 400:
                        d["description"] += "…"
                    display_jobs.append(d)
                payload = json.dumps({"jobs": display_jobs, "total": len(jobs)})
                yield f"event: done\ndata: {payload}\n\n"
                return

            if status == "error":
                yield f"event: error_event\ndata: {error}\n\n"
                return

            time.sleep(0.4)

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control":    "no-cache",
            "X-Accel-Buffering": "no",   # disable Nginx/Railway proxy buffering
        },
    )


@app.get("/download/<job_id>")
def download_csv(job_id: str):
    """Return a CSV file with full (untruncated) job data."""
    with _store_lock:
        entry = _store.get(job_id)
    if not entry or entry["status"] != "done":
        return "Job not found or not complete", 404

    fields = ["title", "location", "employment_type", "work_type",
              "base_pay", "total_compensation", "description", "date_posted", "job_code", "url"]
    headers = ["Job Title", "Location", "Employment Type", "Work Type",
               "Base Pay", "Total Compensation", "Job Description", "Date Posted", "Job Code", "URL"]

    buf = io.StringIO()
    w   = csv.writer(buf)
    w.writerow(headers)
    for job in entry["jobs"]:
        w.writerow([job.get(f, "") for f in fields])

    buf.seek(0)
    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename=jobs_{job_id[:8]}.csv"},
    )


# ── Landing page ───────────────────────────────────────────────────────────────

_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Job Listings Agent</title>
  <script src="https://cdn.tailwindcss.com"></script>
  <style>
    .fade-in { animation: fadeIn 0.2s ease-in; }
    @keyframes fadeIn { from { opacity: 0; transform: translateY(3px); } to { opacity: 1; transform: none; } }
  </style>
</head>
<body class="bg-gray-50 min-h-screen font-sans">

  <div class="max-w-6xl mx-auto px-4 py-12">

    <!-- Header -->
    <div class="mb-10">
      <h1 class="text-3xl font-bold text-gray-900">Job Listings Agent</h1>
      <p class="text-gray-500 mt-1">
        Paste any careers page URL to extract all open roles into a table you can download as CSV.
      </p>
      <p class="text-xs text-gray-400 mt-2">
        Supports Ashby · Greenhouse · Lever · Workable · and generic career pages
      </p>
    </div>

    <!-- Form -->
    <div class="bg-white rounded-2xl shadow-sm border border-gray-200 p-6 mb-6">
      <form id="scrape-form" class="flex gap-3 items-center">
        <input id="url-input" type="url" required
          placeholder="https://apply.workable.com/company   or   https://jobs.ashbyhq.com/company   …"
          class="flex-1 border border-gray-300 rounded-xl px-4 py-3 text-sm focus:outline-none focus:ring-2 focus:ring-blue-500 focus:border-transparent placeholder-gray-400"
        >
        <button id="submit-btn" type="submit"
          class="bg-blue-600 hover:bg-blue-700 disabled:opacity-50 disabled:cursor-not-allowed text-white font-semibold px-6 py-3 rounded-xl text-sm transition-colors whitespace-nowrap">
          Scrape Jobs
        </button>
      </form>
    </div>

    <!-- Log panel -->
    <div id="log-section" class="hidden bg-gray-950 rounded-2xl border border-gray-800 p-5 mb-6">
      <div class="flex items-center gap-2 mb-3">
        <span id="status-dot" class="w-2.5 h-2.5 rounded-full bg-emerald-400 animate-pulse inline-block"></span>
        <span id="log-label" class="text-gray-400 text-xs font-mono uppercase tracking-widest">Running</span>
      </div>
      <div id="log-lines" class="font-mono text-xs text-emerald-300 space-y-0.5 max-h-64 overflow-y-auto leading-relaxed"></div>
    </div>

    <!-- Error panel -->
    <div id="error-section" class="hidden bg-red-50 border border-red-200 rounded-2xl p-5 mb-6">
      <p class="text-red-700 font-semibold">Something went wrong</p>
      <p id="error-msg" class="text-red-600 text-sm mt-1 font-mono"></p>
    </div>

    <!-- Results -->
    <div id="results-section" class="hidden fade-in">
      <div class="flex items-center justify-between mb-4">
        <h2 id="results-title" class="text-lg font-semibold text-gray-800"></h2>
        <button id="download-btn"
          class="flex items-center gap-2 bg-emerald-600 hover:bg-emerald-700 text-white text-sm font-semibold px-5 py-2.5 rounded-xl transition-colors">
          <svg xmlns="http://www.w3.org/2000/svg" class="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="2">
            <path stroke-linecap="round" stroke-linejoin="round" d="M4 16v1a2 2 0 002 2h12a2 2 0 002-2v-1M12 12v6m0 0l-3-3m3 3l3-3M12 4v8"/>
          </svg>
          Download CSV
        </button>
      </div>

      <div class="overflow-x-auto rounded-2xl border border-gray-200 shadow-sm">
        <table class="min-w-full text-sm">
          <thead class="bg-gray-50 border-b border-gray-200">
            <tr>
              <th class="px-4 py-3 text-left text-xs font-semibold text-gray-500 uppercase tracking-wider">Job Title</th>
              <th class="px-4 py-3 text-left text-xs font-semibold text-gray-500 uppercase tracking-wider">Location</th>
              <th class="px-4 py-3 text-left text-xs font-semibold text-gray-500 uppercase tracking-wider">Employment</th>
              <th class="px-4 py-3 text-left text-xs font-semibold text-gray-500 uppercase tracking-wider">Work Type</th>
              <th class="px-4 py-3 text-left text-xs font-semibold text-gray-500 uppercase tracking-wider">Base Pay</th>
              <th class="px-4 py-3 text-left text-xs font-semibold text-gray-500 uppercase tracking-wider">Total Comp</th>
              <th class="px-4 py-3 text-left text-xs font-semibold text-gray-500 uppercase tracking-wider">Date Posted</th>
              <th class="px-4 py-3 text-left text-xs font-semibold text-gray-500 uppercase tracking-wider">Job Code</th>
              <th class="px-4 py-3 text-left text-xs font-semibold text-gray-500 uppercase tracking-wider">Description</th>
              <th class="px-4 py-3 text-left text-xs font-semibold text-gray-500 uppercase tracking-wider">Link</th>
            </tr>
          </thead>
          <tbody id="table-body" class="bg-white divide-y divide-gray-100"></tbody>
        </table>
      </div>
    </div>

  </div><!-- /container -->

  <script>
    let currentJobId = null;

    document.getElementById("scrape-form").addEventListener("submit", async (e) => {
      e.preventDefault();
      const url = document.getElementById("url-input").value.trim();
      if (!url) return;

      reset();
      setSubmitting(true);
      show("log-section");

      const resp = await fetch("/scrape", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url })
      });
      const { job_id, error } = await resp.json();
      if (error) { showError(error); setSubmitting(false); return; }
      currentJobId = job_id;
      listenSSE(job_id);
    });

    function listenSSE(jobId) {
      const es = new EventSource(`/stream/${jobId}`);
      const logEl = document.getElementById("log-lines");

      es.addEventListener("log", e => {
        const div = document.createElement("div");
        div.className = "fade-in";
        div.textContent = e.data;
        logEl.appendChild(div);
        logEl.scrollTop = logEl.scrollHeight;
      });

      es.addEventListener("done", e => {
        es.close();
        const { jobs, total } = JSON.parse(e.data);
        renderResults(jobs, total);
        setLogStatus("Done", false);
        setSubmitting(false);
      });

      es.addEventListener("error_event", e => {
        es.close();
        showError(e.data);
        setLogStatus("Failed", false);
        setSubmitting(false);
      });
    }

    function renderResults(jobs, total) {
      show("results-section");
      document.getElementById("results-title").textContent =
        `${total} job${total !== 1 ? "s" : ""} found`;

      const body = document.getElementById("table-body");
      body.innerHTML = jobs.map(j => `
        <tr class="hover:bg-gray-50 align-top">
          <td class="px-4 py-3 font-medium text-gray-900 min-w-[180px]">${esc(j.title)}</td>
          <td class="px-4 py-3 text-gray-600 whitespace-nowrap">${esc(j.location)}</td>
          <td class="px-4 py-3 text-gray-600 whitespace-nowrap">${badge(j.employment_type, "blue")}</td>
          <td class="px-4 py-3 text-gray-600 whitespace-nowrap">${badge(j.work_type, "purple")}</td>
          <td class="px-4 py-3 text-gray-600 whitespace-nowrap">${esc(j.base_pay)}</td>
          <td class="px-4 py-3 text-gray-600 whitespace-nowrap">${esc(j.total_compensation)}</td>
          <td class="px-4 py-3 text-gray-500 whitespace-nowrap">${esc(j.date_posted)}</td>
          <td class="px-4 py-3 text-gray-500 font-mono text-xs">${esc(j.job_code)}</td>
          <td class="px-4 py-3 text-gray-500 text-xs max-w-xs">${esc(j.description)}</td>
          <td class="px-4 py-3 whitespace-nowrap">
            ${j.url ? `<a href="${esc(j.url)}" target="_blank" class="text-blue-600 hover:underline text-xs">View →</a>` : ""}
          </td>
        </tr>`).join("");

      document.getElementById("download-btn").onclick = () => {
        const a = document.createElement("a");
        a.href = `/download/${currentJobId}`;
        a.download = `jobs_${currentJobId.slice(0,8)}.csv`;
        a.click();
      };
    }

    function badge(text, color) {
      if (!text) return "";
      const colors = {
        blue:   "bg-blue-50 text-blue-700",
        purple: "bg-purple-50 text-purple-700",
      };
      return `<span class="inline-block px-2 py-0.5 rounded text-xs font-medium ${colors[color] || ""}">${esc(text)}</span>`;
    }

    function showError(msg) {
      show("error-section");
      document.getElementById("error-msg").textContent = msg;
    }

    function setLogStatus(label, pulsing) {
      const dot = document.getElementById("status-dot");
      dot.className = "w-2.5 h-2.5 rounded-full inline-block " +
        (pulsing ? "bg-emerald-400 animate-pulse" : "bg-gray-500");
      document.getElementById("log-label").textContent = label;
    }

    function setSubmitting(on) {
      const btn = document.getElementById("submit-btn");
      btn.disabled = on;
      btn.textContent = on ? "Running…" : "Scrape Jobs";
    }

    function show(id)  { document.getElementById(id).classList.remove("hidden"); }
    function hide(id)  { document.getElementById(id).classList.add("hidden"); }

    function reset() {
      ["log-section","results-section","error-section"].forEach(hide);
      document.getElementById("log-lines").innerHTML = "";
      document.getElementById("table-body").innerHTML = "";
      setLogStatus("Running", true);
    }

    function esc(s) {
      return String(s || "")
        .replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }
  </script>
</body>
</html>"""


@app.get("/")
def index():
    return render_template_string(_HTML)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
