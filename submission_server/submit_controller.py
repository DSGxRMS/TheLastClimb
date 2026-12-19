"""Upload a controller to the evaluator and download its Kaggle receipt."""

import argparse
import getpass
import io
import json
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
from zipfile import ZipFile


def submit_controller(controller, base_url, team, token, output):
    if controller.suffix.lower() == ".py":
        buffer = io.BytesIO()
        with ZipFile(buffer, "w") as bundle:
            bundle.write(controller, "controller.py")
        data = buffer.getvalue()
    else:
        data = controller.read_bytes()
    headers = {"Authorization": f"Bearer {token}"}
    request = Request(
        f"{base_url}/teams/{team}/submissions", data=data,
        headers={**headers, "Content-Type": "application/zip"},
    )
    with urlopen(request, timeout=30) as response:
        submitted = json.load(response)
    print(f"Queued {submitted['submission_id']}", flush=True)
    result_request = Request(base_url + submitted["result_path"], headers=headers)
    while True:
        with urlopen(result_request, timeout=30) as response:
            if response.status == 200:
                output.write_bytes(response.read())
                print(f"Saved {output}")
                return
        time.sleep(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("controller", type=Path, help="ZIP with controller.py at its root, or a standalone Python file.")
    parser.add_argument("--url", required=True, help="Public HTTPS evaluator URL, without /docs.")
    parser.add_argument("--team", required=True, help="Team ID issued by the organizer.")
    parser.add_argument("--output", type=Path, default=Path("submission.csv"))
    args = parser.parse_args()

    try:
        url = urlsplit(args.url)
        if url.scheme != "https" or not url.hostname or url.username is not None or url.query or url.fragment:
            raise ValueError("Use the evaluator's public HTTPS URL.")
        if not args.controller.is_file():
            raise ValueError(f"Controller file not found: {args.controller}")
        token = getpass.getpass("Team submission token: ").strip()
        if not token:
            raise ValueError("A team submission token is required.")
        submit_controller(args.controller, args.url.rstrip("/"), args.team, token, args.output)
    except HTTPError as error:
        parser.exit(2, f"Evaluator returned HTTP {error.code}: {error.read().decode(errors='replace')}\n")
    except (URLError, OSError, ValueError) as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
