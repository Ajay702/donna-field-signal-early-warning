"""Build site/index.html from results/report.json (no model calls, no network).

    python3 -m field_signals.build
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    with open(os.path.join(ROOT, "results", "report.json")) as f:
        data = f.read()
    json.loads(data)  # validate
    with open(os.path.join(os.path.dirname(__file__), "template.html")) as f:
        html = f.read()
    html = html.replace("/*DATA*/null", data.replace("</", "<\\/"))
    os.makedirs(os.path.join(ROOT, "site"), exist_ok=True)
    out = os.path.join(ROOT, "site", "index.html")
    with open(out, "w") as f:
        f.write(html)
    print(f"wrote {os.path.relpath(out, ROOT)} ({len(html) // 1024} KB)")


if __name__ == "__main__":
    main()
