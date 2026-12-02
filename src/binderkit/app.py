"""`binderkit app`: the guided page (`docs/EASY_START.md`).

The user this repository is for is a protein engineer with a design table and
an assay budget, not a Python programmer. Everything else here asks them to
install a package, learn five flags and hand-write a JSON record of their own
filters before they see anything at all. Most people will not, and the
reporting-standard gap this repo exists to close does not close by itself.

So: one command, one page in their browser, four steps, and the same
self-contained HTML report at the end.

```
binderkit app
```

What it is, exactly
-------------------
A local HTTP server from the standard library, bound to the loopback
interface, serving one page. **Nothing leaves the machine.** There is no
account, no upload to anywhere, no telemetry and no network call: the
calibration artefact ships inside the package, and the page is a file in it.
The three endpoints are

- `GET  /`          the page;
- `POST /inspect`   your table's bytes in, the proposed plan out;
- `POST /build`     the plan in, the report out;
- `GET  /result/*`  the files just written, so the page can open them.

It is deliberately not a web service. A server on a laptop that reads one
person's file and writes one person's report is a user interface that happens
to speak HTTP, and the hardening below is the hardening that choice needs:
loopback only, a `Host` header check so a hostile page cannot drive it through
the browser, a size cap on the upload, and results served by exact name from a
list this process wrote, never by path.
"""

from __future__ import annotations

import http.server
import json
import logging
import socket
import webbrowser
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from binderkit import bundle, intake
from binderkit import calibration as cal

log = logging.getLogger("binderkit.app")

#: Largest table the page will accept, in bytes. A design table is a few
#: megabytes; a hundred is somebody's mistake, and reading it would hang the
#: single-threaded server that is also drawing their report.
MAX_UPLOAD = 128 * 1024 * 1024

#: Host headers a request may carry. A browser page on another site can make a
#: request to 127.0.0.1, and this is what stops that request being honoured:
#: the attacking page cannot set `Host` to one of these without controlling
#: the name, and cannot read the response cross-origin anyway.
ALLOWED_HOSTS = ("127.0.0.1", "localhost", "[::1]", "::1")

PAGE = Path(__file__).with_name("data") / "app.html"


@dataclass
class Session:
    """One browser's work: the table it uploaded and the files it was given.

    Held in memory for the life of the command. Nothing is written anywhere
    except the output directory the user chose, and the uploaded table is kept
    in memory rather than in a temporary file so that closing the command
    leaves nothing behind.
    """

    outdir: Path
    model: cal.CalibrationModel
    table: Any = None
    reading: intake.Reading | None = None
    input_name: str = "designs.csv"
    #: Files this process wrote, by their served name. `GET /result/<name>`
    #: serves only names in here, which is what keeps the handler from being
    #: a file browser.
    produced: dict[str, Path] | None = None

    def __post_init__(self) -> None:
        if self.produced is None:
            self.produced = {}


class Handler(http.server.BaseHTTPRequestHandler):
    """The four endpoints. One instance per request, as the stdlib server does."""

    server_version = "binderkit"
    sys_version = ""
    session: Session  # set on the server, read through `self.server`

    # -- plumbing ------------------------------------------------------

    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A002
        log.debug("%s %s", self.address_string(), fmt % args)

    @property
    def state(self) -> Session:
        return self.server.session  # type: ignore[attr-defined]

    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        return host in ALLOWED_HOSTS

    def _send(self, code: int, body: bytes, content_type: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        # This page is for one person on one machine; nothing here should be
        # reachable from another page or stored by the browser.
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, payload: dict[str, Any], code: int = HTTPStatus.OK) -> None:
        self._send(code, json.dumps(payload).encode("utf-8"), "application/json; charset=utf-8")

    def _error(self, message: str, code: int = HTTPStatus.BAD_REQUEST) -> None:
        """Every refusal reaches the page as a sentence, never a status code alone."""
        log.warning("%s: %s", code, message)
        self._json({"error": message}, code)

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length") or 0)
        if length > MAX_UPLOAD:
            raise ValueError(
                f"that file is {length / 1e6:.0f} MB, and this page accepts up to "
                f"{MAX_UPLOAD / 1e6:.0f} MB. Use `binderkit report` on the command line "
                "for a table that size."
            )
        return self.rfile.read(length) if length else b""

    # -- GET -----------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802 - stdlib's naming
        if not self._host_ok():
            return self._error("this server answers only to localhost", HTTPStatus.FORBIDDEN)
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            try:
                body = PAGE.read_bytes()
            except OSError as exc:
                return self._error(f"the page is missing from the package: {exc}", 500)
            return self._send(HTTPStatus.OK, body, "text/html; charset=utf-8")
        if path.startswith("/result/"):
            name = unquote(path[len("/result/") :])
            target = (self.state.produced or {}).get(name)
            if target is None or not target.is_file():
                return self._error(f"no result called {name!r}", HTTPStatus.NOT_FOUND)
            kind = {
                ".html": "text/html; charset=utf-8",
                ".csv": "text/csv; charset=utf-8",
                ".json": "application/json; charset=utf-8",
                ".txt": "text/plain; charset=utf-8",
            }.get(target.suffix.lower(), "application/octet-stream")
            return self._send(HTTPStatus.OK, target.read_bytes(), kind)
        return self._error("no such page", HTTPStatus.NOT_FOUND)

    # -- POST ----------------------------------------------------------

    def do_POST(self) -> None:  # noqa: N802 - stdlib's naming
        if not self._host_ok():
            return self._error("this server answers only to localhost", HTTPStatus.FORBIDDEN)
        path = self.path.split("?", 1)[0]
        try:
            body = self._read_body()
        except ValueError as exc:
            return self._error(str(exc), HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
        if path == "/inspect":
            return self._inspect(body)
        if path == "/build":
            return self._build(body)
        return self._error("no such endpoint", HTTPStatus.NOT_FOUND)

    def _inspect(self, body: bytes) -> None:
        """Read the uploaded table and answer with the proposed plan."""
        # Sent percent-encoded by the page: an HTTP header is latin-1, and a
        # filename is whatever the user's filesystem allows.
        name = unquote(self.headers.get("X-Filename") or "") or "designs.csv"
        state = self.state
        try:
            df, reading = intake.read_table(body, name=name)
        except intake.IntakeError as exc:
            return self._error(str(exc))
        state.table, state.reading, state.input_name = df, reading, name

        plan, colmap, suggestions = intake.propose_plan(
            df, reading, sorted(state.model.curves), campaign_id=Path(name).stem
        )
        return self._json(
            {
                "name": name,
                "summary": reading.summary(),
                "n_rows": int(len(df)),
                "notes": reading.notes,
                "warnings": reading.warnings,
                "columns": [str(c) for c in df.columns],
                "fields": [
                    {
                        "field": f.name,
                        "label": f.description,
                        "column": colmap.column(f.name),
                        "confidence": colmap.confidence(f.name),
                        "why": _why(colmap, f.name),
                        "note": _match_note(colmap, f.name),
                        "required": f.required,
                    }
                    for f in _fields()
                ],
                "score_kind": (
                    colmap.matches["score"].curve if "score" in colmap.matches else None
                ),
                "score_kind_why": (
                    colmap.matches["score"].curve_reason if "score" in colmap.matches else ""
                ),
                "curves": sorted(state.model.curves),
                "suggestions": [
                    {
                        "column": s.column,
                        "threshold": s.threshold,
                        "n_out": s.n_out,
                        "evidence": s.evidence,
                        "confidence": s.confidence,
                    }
                    for s in suggestions
                ],
                "campaign_id": plan.record.campaign_id,
                "target": plan.record.target,
                "preview": _preview(df),
                "defaults": plan.outputs.to_dict(),
            }
        )

    def _build(self, body: bytes) -> None:
        """Run the analysis for the plan the page posted, and list the files."""
        state = self.state
        if state.table is None:
            return self._error("no table has been uploaded yet")
        try:
            payload = json.loads(body.decode("utf-8") or "{}")
        except json.JSONDecodeError as exc:
            return self._error(f"could not read the plan from the page: {exc}")
        try:
            plan = intake.Plan.from_dict(payload)
        except intake.IntakeError as exc:
            return self._error(str(exc))
        plan.reading = [*(state.reading.notes if state.reading else []), *plan.reading]

        try:
            result = bundle.build(
                state.table,
                plan,
                state.model,
                state.outdir,
                input_name=state.input_name,
            )
        except bundle.BundleError as exc:
            return self._error(str(exc))
        except Exception as exc:  # noqa: BLE001 - the page must show the reason
            log.exception("build failed")
            return self._error(f"{type(exc).__name__}: {exc}", 500)

        produced = {f.name: f for f in result.files}
        state.produced = produced
        log.info("wrote %d file(s) to %s", len(produced), state.outdir)
        return self._json(
            {
                "verdict": result.verdict,
                "headline": result.headline,
                "sections": [{"title": t, "verdict": v} for t, v in result.sections],
                "warnings": result.warnings,
                "outdir": str(state.outdir),
                "files": [
                    {
                        "name": f.name,
                        "url": f"/result/{f.name}",
                        "bytes": f.stat().st_size,
                        "is_report": f.suffix == ".html",
                    }
                    for f in result.files
                ],
            }
        )


def _fields():  # noqa: ANN202
    from binderkit.schema import FIELDS

    return FIELDS


def _why(colmap, name: str) -> str:  # noqa: ANN001
    m = colmap.matches.get(name)
    if not m or not m.column:
        return "No column in your table resembled this one. Pick it from the list."
    return f"{m.name_reason}; {m.value_reason}."


def _match_note(colmap, name: str) -> str:  # noqa: ANN001
    m = colmap.matches.get(name)
    return " ".join(m.warnings) if m else ""


def _preview(df, rows: int = 5) -> dict[str, Any]:  # noqa: ANN001
    head = df.head(rows)
    return {
        "columns": [str(c) for c in head.columns],
        "rows": [[_cell(v) for v in row] for row in head.itertuples(index=False, name=None)],
    }


def _cell(value: Any) -> str:
    import pandas as pd

    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


class _Server(http.server.ThreadingHTTPServer):
    """A threading server so drawing one report does not freeze the page."""

    daemon_threads = True
    session: Session


def _free_port(preferred: int) -> int:
    """The preferred port if it is free, otherwise one the system picks."""
    if preferred <= 0:
        return 0  # the socket layer's own "give me anything"
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            pass
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def make_server(
    outdir: Path, *, port: int = 8765, model_path: str | None = None
) -> tuple[_Server, str]:
    """Build the server and say where it is listening, without serving yet.

    Separate from `serve` so the tests can drive the endpoints directly: a
    user interface whose only entry point blocks forever is a user interface
    with no tests.
    """
    outdir = Path(outdir).resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    httpd = _Server(("127.0.0.1", _free_port(port)), Handler)
    httpd.session = Session(outdir=outdir, model=cal.load_model(model_path))
    # The port the socket actually got, which is not the one asked for when
    # that one was taken, or when 0 was passed to mean "anything free".
    return httpd, f"http://127.0.0.1:{httpd.server_address[1]}/"


def serve(
    outdir: Path,
    *,
    port: int = 8765,
    open_browser: bool = True,
    model_path: str | None = None,
) -> str:
    """Run the guided page until interrupted, and return the URL it served."""
    httpd, url = make_server(outdir, port=port, model_path=model_path)
    outdir = httpd.session.outdir

    print()
    print(f"  binderkit is waiting at  {url}")
    print(f"  results will be written to  {outdir}")
    print()
    print("  Nothing leaves this machine: the page, the reference curve and the")
    print("  analysis are all local, and there is no network call anywhere in it.")
    print("  Press Ctrl+C to stop.")
    print()
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception as exc:  # noqa: BLE001 - a headless machine is fine
            log.debug("could not open a browser: %s", exc)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n  stopped.")
    finally:
        httpd.server_close()
    return url
