"""Reproduce data/raw/: pick Microsoft Learn troubleshooting articles and copy them in.

Steps (run once, outside CI):
    git clone --depth 1 --filter=blob:none --sparse https://github.com/MicrosoftDocs/SupportArticles-docs.git <scratch>/repo
    cd <scratch>/repo && git config core.longpaths true
    git sparse-checkout set --no-cone "/Outlook/**/*.md" "/Teams/**/*.md" "/SharePoint/**/*.md" "/LICENSE"
    python scripts/fetch_docs.py <scratch>/repo

Selection rule: per product, round-robin across a few troubleshooting categories,
taking articles between 2.5 KB and 14 KB (long enough to be useful, short
enough to be focused), 16 per product. Each Learn URL is checked for HTTP 200.
"""

import json
import os
import re
import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PER_PRODUCT = 16

# product -> (folder in the docs repo, categories to sample, Learn URL base)
GROUPS = {
    "Outlook": ("Outlook/classic-outlook-for-windows",
                ["authentication", "connectivity", "performance", "profiles-and-accounts", "synchronization",
                 "calendaring", "junk-email", "email-management", "data-files"], "outlook"),
    "Teams": ("Teams", ["teams-sign-in", "meetings", "files", "teams-im-presence", "channels", "authentication",
                        "teams-on-windows", "teams-conferencing"], "microsoftteams"),
    "OneDrive": ("SharePoint/OneDrive", ["sync", "setup", "sharing-and-permissions", "administration", "sites"],
                 "sharepoint"),
    "SharePoint": ("SharePoint/SharePointOnline", ["administration", "sharing-and-permissions", "sync",
                                                   "lists-and-libraries", "sites", "search"], "sharepoint"),
}


def learn_url(product: str, rel_path: str) -> str:
    """Docs publish Teams/<x> as /microsoftteams/<x>, and drop the variant folder for Outlook/SharePoint."""
    parts = rel_path[:-3].split("/")
    rest = parts[1:] if parts[0] == "Teams" else parts[2:]
    return f"https://learn.microsoft.com/en-us/troubleshoot/{GROUPS[product][2]}/" + "/".join(rest)


def pick(repo: Path) -> list[dict]:
    chosen = []
    for product, (base, categories, _) in GROUPS.items():
        by_cat = {}
        for cat in categories:
            folder = repo / base / cat
            if not folder.is_dir():
                continue
            for f in sorted(os.listdir(folder)):
                path = folder / f
                if f.endswith(".md") and f.lower() not in ("index.md", "toc.md") and 2500 < path.stat().st_size < 14000:
                    title = re.search(r"^title:\s*(.+)$", path.read_text(encoding="utf-8"), re.M)
                    if title:
                        rel = path.relative_to(repo).as_posix()
                        by_cat.setdefault(cat, []).append({"product": product, "path": rel,
                                                           "title": title.group(1).strip().strip("'\"")})
        picked = []
        while len(picked) < PER_PRODUCT and any(by_cat.values()):
            for cat in list(by_cat):
                if by_cat[cat] and len(picked) < PER_PRODUCT:
                    picked.append(by_cat[cat].pop(0))
        chosen += picked
    return chosen


def main(repo: Path) -> None:
    raw = ROOT / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    rows = []
    for item in pick(repo):
        item["url"] = learn_url(item["product"], item["path"])
        status = urllib.request.urlopen(urllib.request.Request(item["url"], method="HEAD"), timeout=20).status
        assert status == 200, item["url"]
        item["github"] = "https://github.com/MicrosoftDocs/SupportArticles-docs/blob/main/" + item["path"]
        item["file"] = f"{item['product'].lower()}__{Path(item['path']).name.lower()}"
        shutil.copy(repo / item["path"], raw / item["file"])
        rows.append(item)
    (ROOT / "data" / "sources.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print(f"copied {len(rows)} articles")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
