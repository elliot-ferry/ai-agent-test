#!/usr/bin/env python3
"""
Job Listings AI Agent — v2
──────────────────────────
Scrapes job postings from a company's careers page and exports them to Google Sheets.

Supported platforms (direct API — no browser needed):
  • Ashby         jobs.ashbyhq.com/<company>
  • Greenhouse    boards.greenhouse.io/<company>
  • Lever         jobs.lever.co/<company>
  • Workable      apply.workable.com/<company>
  • Generic       Any other URL (uses Playwright for JS-heavy pages)

QUICK START
  1. pip install -r requirements.txt
  2. playwright install chromium          # one-time, for JS-rendered generic sites
  3. export ANTHROPIC_API_KEY=sk-ant-...
  4. python job_agent.py

GOOGLE SHEETS SETUP  (choose one option)
  Option A — OAuth (interactive, opens browser on first run):
    • Go to https://console.cloud.google.com/
    • Enable Google Sheets API and Google Drive API
    • Create OAuth 2.0 credentials (Desktop app type)
    • Download the JSON and set: export GOOGLE_CREDENTIALS_FILE=/path/to/credentials.json

  Option B — Service Account (fully automated):
    • Create a Service Account in Google Cloud Console
    • Download its JSON key
    • Set: export GOOGLE_CREDENTIALS_FILE=/path/to/service-account.json

  If no credentials are configured, data is saved locally as CSV + JSON.
"""

import csv
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from typing import Optional
from urllib.parse import urljoin, urlparse

import anthropic
import requests
from bs4 import BeautifulSoup
from pydantic import BaseModel, Field

# ── Configuration ─────────────────────────────────────────────────────────────

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")
CREDENTIALS_FILE  = os.environ.get("GOOGLE_CREDENTIALS_FILE", "credentials.json")

REQUEST_DELAY       = 1.0    # seconds between HTTP requests
MAX_JOBS            = 500
MAX_PAGES           = 30
MAX_DESCRIPTION_LEN = 5000   # truncate descriptions for Sheets readability

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/121.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}

SHEET_HEADERS = [
    "Job Title",
    "Location (City, State)",
    "Employment Type",
    "Work Type",
    "Base Pay",
    "Total Compensation",
    "Job Description",
    "Date Posted",
    "Job Code",
    "URL",
]

# Field normalization maps (ATS APIs use their own naming conventions)
EMPLOYMENT_TYPE_MAP: dict[str, str] = {
    "FullTime":    "Full time",
    "FULL_TIME":   "Full time",
    "Full-time":   "Full time",
    "Full Time":   "Full time",
    "PartTime":    "Part time",
    "PART_TIME":   "Part time",
    "Part-time":   "Part time",
    "Contractor":  "Contract",
    "CONTRACT":    "Contract",
    "Contract":    "Contract",
    "Internship":  "Contract",
    "INTERNSHIP":  "Contract",
}

WORK_TYPE_MAP: dict[str, str] = {
    "Remote":    "Remote",
    "REMOTE":    "Remote",
    "Hybrid":    "Hybrid",
    "HYBRID":    "Hybrid",
    "OnSite":    "Onsite",
    "ONSITE":    "Onsite",
    "On-site":   "Onsite",
}

# Workable-specific field normalisation
WORKABLE_TYPE_MAP: dict[str, str] = {
    "full":       "Full time",
    "part":       "Part time",
    "contract":   "Contract",
    "temporary":  "Contract",
    "internship": "Contract",
}

WORKABLE_WORKPLACE_MAP: dict[str, str] = {
    "remote":   "Remote",
    "hybrid":   "Hybrid",
    "onsite":   "Onsite",
    "physical": "Onsite",
}


# ── Pydantic models for Claude structured output ──────────────────────────────

class DiscoveredLinks(BaseModel):
    job_urls: list[str] = Field(
        default_factory=list,
        description=(
            "Absolute URLs of individual job-posting detail pages. "
            "Exclude category pages, filter pages, login pages, and external links."
        ),
    )
    next_page_url: Optional[str] = Field(
        None,
        description="URL of the next page of job listings for pagination, or null.",
    )


class JobPosting(BaseModel):
    title:              str = Field("", description="Job title exactly as stated")
    location:           str = Field("", description=(
        "City, State format. Multiple locations separated by ' | ' "
        "(e.g. 'Austin, TX | Tampa, FL | Carpinteria, CA'). "
        "'Remote' if fully remote with no office."
    ))
    employment_type:    str = Field("", description="One of: 'Full time', 'Part time', 'Contract'")
    work_type:          str = Field("", description="One of: 'Onsite', 'Remote', 'Hybrid'")
    base_pay:           str = Field("", description=(
        "Base salary or hourly rate before bonuses/equity, with currency and period "
        "(e.g. '$80K–$100K/yr' or '$22–$31/hr'). Empty if not stated."
    ))
    total_compensation: str = Field("", description=(
        "On-target earnings, total comp, or OTE including bonuses/commissions/equity "
        "(e.g. '$68K–$93.5K OTE/yr'). Empty if not stated separately from base pay."
    ))
    description:        str = Field("", description="Complete job description text")
    date_posted:        str = Field("", description="Posting date from datePosted JSON-LD or page. ISO preferred.")
    job_code:           str = Field("", description="Requisition/Job ID code (e.g. REQ-1234). Empty if none.")


# ── Generic HTTP helpers ──────────────────────────────────────────────────────

def fetch(url: str, retries: int = 3) -> Optional[requests.Response]:
    """GET with retries. Returns Response or None."""
    for attempt in range(retries):
        try:
            r = requests.get(url, headers=HEADERS, timeout=30)
            r.raise_for_status()
            return r
        except requests.RequestException as exc:
            if attempt < retries - 1:
                time.sleep(1.5 ** attempt)
            else:
                print(f"    ⚠  HTTP error for {url}: {exc}")
    return None


def post_json(url: str, payload: dict, retries: int = 3) -> Optional[dict]:
    """POST JSON and return parsed response dict, or None on failure."""
    for attempt in range(retries):
        try:
            r = requests.post(
                url,
                json=payload,
                headers={**HEADERS, "Content-Type": "application/json"},
                timeout=30,
            )
            r.raise_for_status()
            return r.json()
        except Exception as exc:
            if attempt < retries - 1:
                time.sleep(1.5 ** attempt)
            else:
                print(f"    ⚠  POST failed for {url}: {exc}")
    return None


# ── Playwright (JS rendering) ─────────────────────────────────────────────────

def fetch_with_playwright(url: str) -> Optional[str]:
    """
    Render a JavaScript-heavy page with Playwright and return the full HTML.

    Uses 'domcontentloaded' instead of 'networkidle' so that sites which
    continuously fire background XHR requests (e.g. iCIMS) don't time out.
    After load, all frames are checked — the one with the most readable text
    is returned (handles iCIMS-style sites where content lives inside an iframe).

    Requires: pip install playwright && playwright install chromium
    """
    try:
        from playwright.sync_api import sync_playwright  # type: ignore
    except ImportError:
        print("    ⚠  Playwright not installed.")
        print("       Fix:  pip install playwright && playwright install chromium")
        return None

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            ctx = browser.new_context(user_agent=HEADERS["User-Agent"])
            page = ctx.new_page()

            # Block heavy resources that don't affect text content
            def _block_heavy(route, request):
                if request.resource_type in ("image", "media", "font"):
                    route.abort()
                else:
                    route.continue_()
            page.route("**/*", _block_heavy)

            # domcontentloaded fires reliably; networkidle never completes on
            # sites that make continuous background XHR requests (e.g. iCIMS).
            page.goto(url, wait_until="domcontentloaded", timeout=45_000)
            page.wait_for_timeout(1_500)  # let initial JS run

            # ── auto-dismiss cookie / consent banners ─────────────────────────
            # Many sites block scraping until the user accepts cookies.
            # We try common button selectors and text patterns.
            _CONSENT_SELECTORS = [
                "button[id*='accept']", "button[id*='cookie']",
                "button[class*='accept']", "button[class*='cookie']",
                "[data-testid*='accept']", "[aria-label*='Accept']",
                "#onetrust-accept-btn-handler",
                ".cc-accept", ".cc-btn.cc-allow",
                "#CybotCookiebotDialogBodyLevelButtonLevelOptinAllowAll",
            ]
            _CONSENT_TEXTS = [
                "accept all", "accept cookies", "allow all",
                "i agree", "agree and continue", "got it", "ok",
            ]
            for sel in _CONSENT_SELECTORS:
                try:
                    btn = page.query_selector(sel)
                    if btn and btn.is_visible():
                        btn.click()
                        page.wait_for_timeout(600)
                        break
                except Exception:
                    pass
            else:
                # Fallback: scan buttons by visible text
                try:
                    for btn in page.query_selector_all("button"):
                        txt = (btn.inner_text() or "").strip().lower()
                        if any(txt == t for t in _CONSENT_TEXTS):
                            if btn.is_visible():
                                btn.click()
                                page.wait_for_timeout(600)
                                break
                except Exception:
                    pass

            page.wait_for_timeout(1_000)  # let content re-render after consent

            # ── pick the frame with the most readable text content ────────────
            # iCIMS embeds all job content inside an iframe (in_iframe=1).
            # The outer shell has ~80 chars; the content frame has ~10 000+.
            best_html = page.content()
            best_len  = len(BeautifulSoup(best_html, "lxml").get_text(strip=True))

            for frame in page.frames[1:]:  # index 0 is already the main frame
                try:
                    f_html = frame.content()
                    f_len  = len(BeautifulSoup(f_html, "lxml").get_text(strip=True))
                    if f_len > best_len:
                        best_html = f_html
                        best_len  = f_len
                except Exception:
                    continue

            browser.close()
            return best_html
    except Exception as exc:
        print(f"    ⚠  Playwright rendering failed: {exc}")
        return None


def needs_js_rendering(html: str) -> bool:
    """
    Return True when the HTML looks like an empty JS app shell:
    either very few real links, or a React/Next root div with minimal text.
    """
    soup = BeautifulSoup(html, "lxml")
    real_links = [
        a for a in soup.find_all("a", href=True)
        if a.get_text(strip=True) and not a["href"].startswith("#")
    ]
    if len(real_links) < 8:
        return True
    for div_id in ("root", "__next", "app"):
        div = soup.find(id=div_id)
        if div and len(div.get_text(strip=True)) < 300:
            return True
    return False


# ── HTML content helpers ──────────────────────────────────────────────────────

def html_to_links_text(html: str, base_url: str) -> str:
    """Compact 'link text → absolute URL' listing for Claude to analyze."""
    soup = BeautifulSoup(html, "lxml")
    seen: set[str] = set()
    lines: list[str] = []
    for a in soup.find_all("a", href=True):
        abs_url = urljoin(base_url, a["href"])
        text = a.get_text(" ", strip=True)[:120]
        if abs_url not in seen and text:
            seen.add(abs_url)
            lines.append(f"{text} → {abs_url}")
    return "\n".join(lines[:1000])


def html_to_page_text(html: str) -> str:
    """
    Extract readable text from a job page.
    JSON-LD blocks are prepended because they hold datePosted, salary, etc.
    """
    soup = BeautifulSoup(html, "lxml")

    json_ld_parts: list[str] = []
    for script in soup.find_all("script", type="application/ld+json"):
        raw = (script.string or "").strip()
        if raw:
            json_ld_parts.append(raw)

    for tag in soup.find_all(["script", "style", "nav", "footer",
                               "header", "aside", "noscript"]):
        tag.decompose()

    parts: list[str] = []
    if json_ld_parts:
        parts.append("=== JSON-LD STRUCTURED DATA ===")
        parts.extend(json_ld_parts)
        parts.append("\n=== PAGE TEXT ===")
    parts.append(soup.get_text("\n", strip=True))
    return "\n".join(parts)[:45_000]


def html_to_plain(html_fragment: str) -> str:
    """Strip HTML tags from a fragment and return plain text."""
    return BeautifulSoup(html_fragment or "", "lxml").get_text("\n", strip=True)


# ── ATS platform detection ────────────────────────────────────────────────────

def detect_platform(url: str) -> tuple[str, str]:
    """
    Return (platform, org_slug).
    platform is one of: 'ashby', 'greenhouse', 'lever', 'generic'
    """
    parsed = urlparse(url)
    netloc = parsed.netloc.lower()
    path   = parsed.path.strip("/")
    slug   = path.split("/")[0] if path else ""

    if netloc == "jobs.ashbyhq.com":
        return "ashby", slug
    if netloc in ("boards.greenhouse.io", "boards-api.greenhouse.io"):
        return "greenhouse", slug
    if netloc == "jobs.lever.co":
        return "lever", slug
    if netloc == "apply.workable.com":
        return "workable", slug
    return "generic", ""


# ── Ashby API ─────────────────────────────────────────────────────────────────

_ASHBY_GQL = "https://jobs.ashbyhq.com/api/non-user-graphql"

_ASHBY_BOARD_QUERY = """
query ApiJobBoardWithTeams($organizationHostedJobsPageName: String!) {
  jobBoard: jobBoardWithTeams(organizationHostedJobsPageName: $organizationHostedJobsPageName) {
    jobPostings {
      id
      title
      employmentType
      compensationTierSummary
      locationName
      locationAddress
    }
  }
}
"""

_ASHBY_JOB_QUERY = """
query ApiJobPosting($organizationHostedJobsPageName: String!, $jobPostingId: String!) {
  jobPosting(organizationHostedJobsPageName: $organizationHostedJobsPageName, jobPostingId: $jobPostingId) {
    publishedDate
    descriptionHtml
  }
}
"""


def _ashby_work_type(location_name: str) -> str:
    """Infer Onsite/Remote/Hybrid from Ashby's locationName string."""
    if not location_name:
        return ""
    loc = location_name.lower()
    if "remote" in loc:
        return "Remote"
    if "hybrid" in loc:
        return "Hybrid"
    # Any specific city/office implies onsite
    return "Onsite"


def fetch_ashby_jobs(org_slug: str, client: anthropic.Anthropic) -> list[dict]:
    """Fetch all Ashby jobs via GraphQL. Returns list of job dicts."""
    print(f"  → Using Ashby GraphQL API for '{org_slug}'")

    # ── 1. Fetch job listing ──────────────────────────────────────────────────
    data = post_json(
        f"{_ASHBY_GQL}?op=ApiJobBoardWithTeams",
        {
            "operationName": "ApiJobBoardWithTeams",
            "variables": {"organizationHostedJobsPageName": org_slug},
            "query": _ASHBY_BOARD_QUERY,
        },
    )
    if not data:
        print("  ⚠  Ashby board API returned nothing.")
        return []

    if "errors" in data:
        for err in data["errors"]:
            print(f"  ⚠  Ashby API error: {err.get('message')}")
        return []

    postings = (
        data.get("data", {})
            .get("jobBoard", {})
            .get("jobPostings", [])
    ) or []
    print(f"  ✓ Ashby API: {len(postings)} job postings found")

    jobs: list[dict] = []

    for i, p in enumerate(postings, 1):
        job_id  = p.get("id", "")
        job_url = f"https://jobs.ashbyhq.com/{org_slug}/{job_id}"

        # Location: prefer locationAddress (City, State) over locationName (e.g. "SF Hybrid")
        location = p.get("locationAddress") or p.get("locationName") or ""

        emp_type  = EMPLOYMENT_TYPE_MAP.get(p.get("employmentType", ""), p.get("employmentType", ""))
        work_type = _ashby_work_type(p.get("locationName", ""))
        base_pay  = p.get("compensationTierSummary") or ""

        # ── 2. Fetch individual job for description + published date ──────────
        print(f"  [{i:>3}/{len(postings)}] {p.get('title', '')}  ({job_id})")
        description = ""
        date_posted = ""

        detail_data = post_json(
            f"{_ASHBY_GQL}?op=ApiJobPosting",
            {
                "operationName": "ApiJobPosting",
                "variables": {
                    "organizationHostedJobsPageName": org_slug,
                    "jobPostingId": job_id,
                },
                "query": _ASHBY_JOB_QUERY,
            },
        )
        if detail_data and "errors" not in detail_data:
            detail = detail_data.get("data", {}).get("jobPosting") or {}
            date_posted = detail.get("publishedDate") or ""
            description = html_to_plain(detail.get("descriptionHtml") or "")

        # Fallback: Playwright + Claude if API gave no description
        if not description:
            resp = fetch(job_url)
            html = resp.text if resp else None
            if html and needs_js_rendering(html):
                html = fetch_with_playwright(job_url) or html
            if html:
                content = html_to_page_text(html)
                extracted = _claude_extract(client, content, job_url)
                if extracted:
                    description = extracted.description
                    if not date_posted:
                        date_posted = extracted.date_posted

        jobs.append({
            "title":              p.get("title", ""),
            "location":           location,
            "employment_type":    emp_type,
            "work_type":          work_type,
            "base_pay":           base_pay,
            "total_compensation": "",
            "description":        description,
            "date_posted":        date_posted,
            "job_code":           job_id,
            "url":             job_url,
        })

        if i < len(postings):
            time.sleep(REQUEST_DELAY)

    return jobs


# ── Greenhouse API ────────────────────────────────────────────────────────────

def fetch_greenhouse_jobs(org_slug: str, client: anthropic.Anthropic) -> list[dict]:
    """Fetch all Greenhouse jobs via public REST API."""
    print(f"  → Using Greenhouse REST API for '{org_slug}'")
    api_url = f"https://boards-api.greenhouse.io/v1/boards/{org_slug}/jobs?content=true"

    resp = fetch(api_url)
    if not resp:
        return []

    postings = resp.json().get("jobs", [])
    print(f"  ✓ Greenhouse API: {len(postings)} jobs found")

    jobs: list[dict] = []
    for i, p in enumerate(postings, 1):
        job_id  = str(p.get("id", ""))
        job_url = p.get("absolute_url", f"https://boards.greenhouse.io/{org_slug}/jobs/{job_id}")
        title   = p.get("title", "")

        location = ""
        loc_obj = p.get("location") or {}
        if isinstance(loc_obj, dict):
            location = loc_obj.get("name", "")
        elif isinstance(loc_obj, str):
            location = loc_obj

        # Greenhouse content is HTML
        description = html_to_plain(p.get("content", ""))

        # updated_at is ISO format: "2024-01-15T10:00:00.000Z"
        date_posted = (p.get("updated_at") or "")[:10]

        # Metadata may contain employment type / work type
        employment_type = ""
        work_type       = ""
        for meta in p.get("metadata") or []:
            name = (meta.get("name") or "").lower()
            val  = str(meta.get("value") or "")
            if "employment" in name or "type" in name:
                employment_type = EMPLOYMENT_TYPE_MAP.get(val, val)
            elif "remote" in name or "location type" in name or "work" in name:
                work_type = WORK_TYPE_MAP.get(val, val)

        print(f"  [{i:>3}/{len(postings)}] {title}")
        jobs.append({
            "title":              title,
            "location":           location,
            "employment_type":    employment_type,
            "work_type":          work_type,
            "base_pay":           "",
            "total_compensation": "",
            "description":        description,
            "date_posted":        date_posted,
            "job_code":           job_id,
            "url":                job_url,
        })

        if i < len(postings):
            time.sleep(REQUEST_DELAY * 0.5)  # Greenhouse API is more tolerant

    return jobs


# ── Lever API ─────────────────────────────────────────────────────────────────

def fetch_lever_jobs(org_slug: str, client: anthropic.Anthropic) -> list[dict]:
    """Fetch all Lever jobs via public postings API."""
    print(f"  → Using Lever REST API for '{org_slug}'")
    api_url = f"https://api.lever.co/v0/postings/{org_slug}?mode=json"

    resp = fetch(api_url)
    if not resp:
        return []

    postings = resp.json() if isinstance(resp.json(), list) else []
    print(f"  ✓ Lever API: {len(postings)} jobs found")

    jobs: list[dict] = []
    for i, p in enumerate(postings, 1):
        job_id  = p.get("id", "")
        job_url = p.get("hostedUrl") or f"https://jobs.lever.co/{org_slug}/{job_id}"
        title   = p.get("text", "")

        cats = p.get("categories") or {}
        location    = cats.get("location", "")
        commitment  = cats.get("commitment", "")
        emp_type    = EMPLOYMENT_TYPE_MAP.get(commitment, commitment)

        # createdAt is Unix ms timestamp
        created_ms  = p.get("createdAt", 0)
        date_posted = ""
        if created_ms:
            try:
                dt = datetime.fromtimestamp(created_ms / 1000, tz=timezone.utc)
                date_posted = dt.strftime("%Y-%m-%d")
            except Exception:
                pass

        description = html_to_plain(p.get("description", "") + p.get("descriptionBody", ""))
        additional  = html_to_plain(p.get("additional", ""))
        if additional:
            description = (description + "\n\n" + additional).strip()

        print(f"  [{i:>3}/{len(postings)}] {title}")
        jobs.append({
            "title":              title,
            "location":           location,
            "employment_type":    emp_type,
            "work_type":          "",
            "base_pay":           "",
            "total_compensation": "",
            "description":        description,
            "date_posted":        date_posted,
            "job_code":           job_id,
            "url":                job_url,
        })

        if i < len(postings):
            time.sleep(REQUEST_DELAY * 0.3)

    return jobs


# ── Workable API ──────────────────────────────────────────────────────────────

_WORKABLE_API = "https://apply.workable.com/api"

# Regex patterns used to pull a salary out of free-text HTML
_SALARY_RE = re.compile(
    r"""
    (?:
        \$[\d,]+(?:\.\d+)?               # $120,000
        (?:\s*[-–—]\s*\$[\d,]+(?:\.\d+)?)? # optional range: – $150,000
        (?:\s*(?:USD|CAD|AUD|GBP|EUR))?  # optional currency code
        (?:\s*/\s*(?:yr|year|hr|hour|mo|month|week|wk|annum|annually))? # period
    )
    """,
    re.VERBOSE | re.IGNORECASE,
)


def _workable_extract_pay(benefits_html: str) -> tuple[str, str]:
    """
    Extract (base_pay, total_compensation) from Workable benefits HTML.

    Tries to classify each salary amount by the surrounding text:
    • Lines mentioning 'base', 'salary', 'hourly', '/hr'   → base_pay
    • Lines mentioning 'OTE', 'on target', 'total', 'bonus' → total_compensation
    • First unclassified amount falls back to base_pay.
    """
    text  = html_to_plain(benefits_html)
    lines = text.splitlines()

    base_pay  = ""
    total_comp = ""

    for line in lines:
        amounts = _SALARY_RE.findall(line)
        if not amounts:
            continue
        amount_str = " – ".join(m.strip() for m in amounts[:2])
        lower = line.lower()
        if any(k in lower for k in ("base", "hourly", "/hr", "per hour", "salary")):
            if not base_pay:
                base_pay = amount_str
        elif any(k in lower for k in ("ote", "on target", "on-target", "total comp",
                                      "incentive", "bonus", "commission", "variable")):
            if not total_comp:
                total_comp = amount_str
        else:
            # First unclassified amount → base pay; second → total comp
            if not base_pay:
                base_pay = amount_str
            elif not total_comp:
                total_comp = amount_str

    return base_pay, total_comp


def fetch_workable_jobs(org_slug: str, client: anthropic.Anthropic) -> list[dict]:
    """
    Fetch all Workable jobs via the public API.

    Listing:  POST /api/v3/accounts/{slug}/jobs   → id, shortcode, title,
              type, workplace, remote, location, code, published
    Detail:   GET  /api/v2/accounts/{slug}/jobs/{shortcode}  → +description,
              requirements, benefits (HTML)
    """
    print(f"  → Using Workable API for '{org_slug}'")

    # ── 1. Fetch job listing ──────────────────────────────────────────────────
    list_resp = post_json(
        f"{_WORKABLE_API}/v3/accounts/{org_slug}/jobs",
        {"query": "", "location": [], "department": [], "worktype": [], "remote": []},
    )
    if not list_resp:
        print("  ⚠  Workable listing API returned nothing.")
        return []

    postings = list_resp.get("results", [])
    print(f"  ✓ Workable API: {len(postings)} job postings found")

    jobs: list[dict] = []

    for i, p in enumerate(postings, 1):
        shortcode = p.get("shortcode", "")
        job_url   = f"https://apply.workable.com/{org_slug}/j/{shortcode}/"
        title     = p.get("title", "")

        # Location — use the `locations` array when present (supports multi-location jobs);
        # fall back to the single `location` object.
        def _fmt_loc(loc: dict) -> str:
            city   = loc.get("city", "").strip()
            region = loc.get("region", "").strip() or loc.get("country", "").strip()
            return f"{city}, {region}".strip(", ") if city else region

        locs_arr = [l for l in (p.get("locations") or []) if not l.get("hidden")]
        if not locs_arr:
            locs_arr = [p.get("location") or {}]
        location = " | ".join(filter(None, (_fmt_loc(l) for l in locs_arr)))

        # Employment & work type
        employment_type = WORKABLE_TYPE_MAP.get(p.get("type") or "", "")
        work_type       = WORKABLE_WORKPLACE_MAP.get(
            (p.get("workplace") or "").lower(), ""
        )
        if not work_type and p.get("remote"):
            work_type = "Remote"

        # Date posted
        date_posted = (p.get("published") or "")[:10]

        # Internal job code (Workable's own shortcode vs company's req code)
        job_code = p.get("code") or shortcode

        # ── 2. Fetch detail for description + pay ────────────────────────────
        print(f"  [{i:>3}/{len(postings)}] {title}  ({shortcode})")
        description = ""
        base_pay    = ""
        total_comp  = ""

        detail_resp = fetch(f"{_WORKABLE_API}/v2/accounts/{org_slug}/jobs/{shortcode}")
        if detail_resp:
            d = detail_resp.json()

            # Build full description from all text sections
            desc_html = d.get("description", "") or ""
            req_html  = d.get("requirements", "") or ""
            ben_html  = d.get("benefits", "") or ""

            parts = []
            if desc_html:
                parts.append(html_to_plain(desc_html))
            if req_html:
                parts.append("Requirements:\n" + html_to_plain(req_html))
            if ben_html:
                parts.append("Benefits:\n" + html_to_plain(ben_html))
            description = "\n\n".join(filter(None, parts))

            # Extract base pay and total compensation from benefits text
            if ben_html:
                base_pay, total_comp = _workable_extract_pay(ben_html)

            # Detail may refine employment/workplace
            if not employment_type:
                employment_type = WORKABLE_TYPE_MAP.get(d.get("type") or "", "")
            if not work_type:
                work_type = WORKABLE_WORKPLACE_MAP.get(
                    (d.get("workplace") or "").lower(), ""
                )

        jobs.append({
            "title":              title,
            "location":           location,
            "employment_type":    employment_type,
            "work_type":          work_type,
            "base_pay":           base_pay,
            "total_compensation": total_comp,
            "description":        description,
            "date_posted":        date_posted,
            "job_code":           job_code,
            "url":                job_url,
        })

        if i < len(postings):
            time.sleep(REQUEST_DELAY * 0.5)  # Workable API is permissive

    return jobs


# ── Claude extraction (generic / fallback) ────────────────────────────────────

def _claude_extract(
    client: anthropic.Anthropic, page_content: str, job_url: str
) -> Optional[JobPosting]:
    """Call Claude to extract structured job data from raw page text."""
    prompt = (
        f"Extract structured job data from this page.\nSource URL: {job_url}\n\n"
        "Guidelines:\n"
        "• date_posted — check JSON-LD 'datePosted' first, then any visible date.\n"
        "• job_code — look for 'Requisition ID', 'Job ID', 'Req #', 'JR-', 'R-0', etc.\n"
        "• location — 'City, State' format. If multiple offices/locations are listed, "
        "  separate each with ' | ' (e.g. 'Austin, TX | Tampa, FL | Carpinteria, CA'). "
        "  Use JSON-LD jobLocation array if present. 'Remote' only if fully remote with no office.\n"
        "• employment_type — normalize to 'Full time', 'Part time', or 'Contract'.\n"
        "• work_type — normalize to 'Onsite', 'Remote', or 'Hybrid'.\n"
        "• base_pay — base salary or hourly rate BEFORE bonuses/equity, with currency + period "
        "  (e.g. '$22–$31/hr', '$80K–$100K/yr'). Look for 'Base Pay Range', 'Base Salary', etc.\n"
        "• total_compensation — OTE, on-target earnings, or total comp INCLUDING bonuses/equity "
        "  (e.g. '$68K–$93.5K OTE/yr'). Look for 'On Target Earning', 'OTE', 'Total Comp', etc. "
        "  Leave empty if not stated separately from base pay.\n"
        "• description — full job description text.\n"
        "• Use empty string for any field not found.\n\n"
        f"PAGE CONTENT:\n{page_content}"
    )
    try:
        resp = client.messages.parse(
            model="claude-opus-4-6",
            max_tokens=16000,
            thinking={"type": "adaptive"},
            messages=[{"role": "user", "content": prompt}],
            output_format=JobPosting,
        )
        return resp.parsed_output
    except Exception as exc:
        print(f"    ⚠  Claude extraction failed: {exc}")
        return None


def _claude_discover(
    client: anthropic.Anthropic, html: str, page_url: str
) -> DiscoveredLinks:
    """Ask Claude to identify job-posting URLs in a rendered page's link list."""
    links_text = html_to_links_text(html, page_url)
    base_domain = f"{urlparse(page_url).scheme}://{urlparse(page_url).netloc}"

    if not links_text.strip():
        return DiscoveredLinks()

    prompt = (
        f"I am scraping job listings from: {page_url}\n"
        f"Base domain: {base_domain}\n\n"
        "Links found on the page (format: 'text → URL'):\n\n"
        f"{links_text}\n\n"
        "Return:\n"
        "• job_urls — URLs that open a single job-posting detail page "
        "(has description + apply button). Exclude index/filter/login/external URLs.\n"
        "• next_page_url — URL for the next page of job listings, or null."
    )
    try:
        resp = client.messages.parse(
            model="claude-opus-4-6",
            max_tokens=4096,
            messages=[{"role": "user", "content": prompt}],
            output_format=DiscoveredLinks,
        )
        return resp.parsed_output or DiscoveredLinks()
    except Exception as exc:
        print(f"    ⚠  Link discovery failed: {exc}")
        return DiscoveredLinks()


def scrape_generic_site(
    start_url: str, client: anthropic.Anthropic
) -> list[dict]:
    """
    Generic scraper for sites not covered by an ATS API.
    Uses Playwright when the page is JavaScript-rendered.
    """
    print("  → Generic scraper (with Playwright fallback for JS pages)")

    # ── Phase A: discover all job URLs ────────────────────────────────────────
    all_job_urls: list[str] = []
    current_url: Optional[str] = start_url
    page_num = 0

    while current_url and page_num < MAX_PAGES and len(all_job_urls) < MAX_JOBS:
        page_num += 1
        print(f"\n  [Discovery] Page {page_num}: {current_url}")

        resp = fetch(current_url)
        html = resp.text if resp else None

        if html is None:
            break

        if needs_js_rendering(html):
            print("    → Page is JS-rendered, launching Playwright …")
            rendered = fetch_with_playwright(current_url)
            if rendered:
                html = rendered
            else:
                print("    ⚠  Playwright unavailable; link discovery may be incomplete.")

        discovered = _claude_discover(client, html, current_url)
        new_urls = [u for u in discovered.job_urls if u not in all_job_urls]
        all_job_urls.extend(new_urls)
        print(f"    {len(new_urls)} new job links  (total: {len(all_job_urls)})")

        nxt = discovered.next_page_url
        current_url = nxt if (nxt and nxt != current_url) else None
        if current_url:
            time.sleep(REQUEST_DELAY)

    if not all_job_urls:
        return []

    # ── Phase B: extract data from each job page ──────────────────────────────
    print(f"\n  Extracting data from {len(all_job_urls)} job pages …\n")
    jobs: list[dict] = []
    total = min(len(all_job_urls), MAX_JOBS)

    for i, job_url in enumerate(all_job_urls[:MAX_JOBS], 1):
        print(f"  [{i:>3}/{total}] {job_url}")

        resp = fetch(job_url)
        html = resp.text if resp else None

        if html and needs_js_rendering(html):
            rendered = fetch_with_playwright(job_url)
            if rendered:
                html = rendered

        if not html:
            continue

        content  = html_to_page_text(html)
        posting  = _claude_extract(client, content, job_url)

        if posting:
            data = posting.model_dump()
            data["url"] = job_url
            jobs.append(data)
            print(f"         ✓  {posting.title or '(no title)'}  |  {posting.location or '(no location)'}")

        if i < total:
            time.sleep(REQUEST_DELAY)

    return jobs


# ── Google Sheets export ──────────────────────────────────────────────────────

def _is_service_account(path: str) -> bool:
    try:
        with open(path) as f:
            return json.load(f).get("type") == "service_account"
    except Exception:
        return False


def setup_google_sheets(credentials_file: str, sheet_name: str):
    import gspread
    from google.oauth2.service_account import Credentials

    scopes = [
        "https://spreadsheets.google.com/feeds",
        "https://www.googleapis.com/auth/drive",
    ]
    if os.path.exists(credentials_file) and _is_service_account(credentials_file):
        creds = Credentials.from_service_account_file(credentials_file, scopes=scopes)
        gc = gspread.authorize(creds)
        print(f"    ✓ Authenticated via service account")
    else:
        oauth_creds = credentials_file if os.path.exists(credentials_file) else None
        gc = gspread.oauth(credentials_filename=oauth_creds)
        print("    ✓ Authenticated via OAuth")

    spreadsheet = gc.create(sheet_name)
    ws = spreadsheet.sheet1
    ws.update([SHEET_HEADERS], "A1")
    ws.format("A1:J1", {"textFormat": {"bold": True}})
    return spreadsheet, ws


def write_rows(worksheet, jobs: list[dict]) -> None:
    rows = [
        [
            j.get("title", ""),
            j.get("location", ""),
            j.get("employment_type", ""),
            j.get("work_type", ""),
            j.get("base_pay", ""),
            j.get("total_compensation", ""),
            (j.get("description") or "")[:MAX_DESCRIPTION_LEN],
            j.get("date_posted", ""),
            j.get("job_code", ""),
            j.get("url", ""),
        ]
        for j in jobs
    ]
    worksheet.append_rows(rows, value_input_option="USER_ENTERED")


# ── Local fallback ────────────────────────────────────────────────────────────

def save_locally(jobs: list[dict]) -> tuple[str, str]:
    ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = f"jobs_{ts}.json"
    csv_path  = f"jobs_{ts}.csv"

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(jobs, f, indent=2, ensure_ascii=False)

    fields = ["title", "location", "employment_type", "work_type",
              "base_pay", "total_compensation", "description", "date_posted", "job_code", "url"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(jobs)

    return json_path, csv_path


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    print()
    print("═" * 64)
    print("   Job Listings AI Agent  (v2)")
    print("═" * 64)
    print()

    if not ANTHROPIC_API_KEY:
        print("✗  ANTHROPIC_API_KEY is not set.")
        print("   Run:  export ANTHROPIC_API_KEY=sk-ant-...")
        sys.exit(1)

    url = input("Company job listings URL: ").strip()
    if not url:
        sys.exit("No URL provided.")
    if not url.startswith("http"):
        url = "https://" + url

    netloc       = urlparse(url).netloc
    default_name = f"Job Listings — {netloc} — {datetime.now().strftime('%Y-%m-%d')}"
    sheet_name   = input(f"Spreadsheet name [{default_name}]: ").strip() or default_name
    print()

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    # ── Phase 1: collect job data ─────────────────────────────────────────────
    platform, org_slug = detect_platform(url)
    print(f"[1/3] Collecting job data  (platform: {platform})\n")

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

    print()
    if not jobs:
        print("✗  No jobs were collected.")
        print()
        if platform == "generic":
            print("   Tips:")
            print("   • Make sure Playwright is set up:  playwright install chromium")
            print("   • The page may require login or a VPN.")
        sys.exit(1)

    print(f"✓  Collected {len(jobs)} jobs.")
    print()

    # ── Phase 2: export to Google Sheets ─────────────────────────────────────
    print(f'[2/3] Exporting to Google Sheets: "{sheet_name}" …\n')

    exported = False
    try:
        spreadsheet, ws = setup_google_sheets(CREDENTIALS_FILE, sheet_name)
        write_rows(ws, jobs)
        exported = True
        print()
        print("✅  Done!")
        print(f"    Spreadsheet: {spreadsheet.url}")
        print()
    except ImportError:
        print("    ⚠  gspread is not installed:  pip install gspread google-auth")
    except Exception as exc:
        print(f"    ⚠  Google Sheets export failed: {exc}")

    if not exported:
        json_path, csv_path = save_locally(jobs)
        print()
        print("    Data saved locally:")
        print(f"      {json_path}")
        print(f"      {csv_path}")
        print()
        print("    Import the CSV into Google Sheets:")
        print("      sheets.new → File → Import → Upload")
        print()
        print("    To enable Google Sheets export, see setup instructions at the")
        print("    top of this file:  head -45 job_agent.py")
        print()


if __name__ == "__main__":
    main()
