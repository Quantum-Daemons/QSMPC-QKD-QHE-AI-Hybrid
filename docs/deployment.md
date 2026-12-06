# Deployment runbook

The canonical deploy procedure for the public demo, and its single source.

Three things below are not obvious, were each learned by breaking a live deploy, and are the reason
this file exists rather than a README paragraph: `!override` on the ports list, the shared-Caddy
network, and clone-verify before touching the live tree.

## Run it, do not follow it: `scripts/deploy_demo.sh`

The sequence below is also a script, and the script is the preferred form. Under the owner's rule of
2026-11-14 the demo serves only merged `main`: once a pull request merges, `--return-to-main` checks
out `origin/main` on the box, rebuilds and starts it, and verifies it, and the pages are then checked
live. Before the rule a round deployed its branch first and returned the box to `main` after the
merge; that return came due after the session that ran the deploy had ended, and as a manual step it
was skipped for many rounds. The script can still deploy a branch, which the rule no longer does.

    bash scripts/deploy_demo.sh --return-to-main  # after the merge: deploy main, verify the public name on this box
    bash scripts/deploy_demo.sh <branch>          # a branch: the script's other form, not used under the rule

It asserts rather than assumes: the build's exit status is captured, the container's networks are
checked against the shared-proxy requirement (the 502 trap below), the public name must answer 200
from the box itself, and `--return-to-main` re-reads the branch afterwards rather than trusting the
checkout. The box is read through a resolve pinned to its own address (the one ssh connects to, or
`QSH_DEMO_ADDRESS`), and the name as DNS resolves it is reported beside it, as a note when another
machine answers it: during a move between hosts the name can reach a different machine, and a pass
read through DNS alone would describe that machine (found during the move of 2026-11-19). Connection details
come from `QSH_DEMO_SSH`, `QSH_DEMO_DIR`, `QSH_DEMO_URL`, `PROXY_NETWORK` and, optionally, `QSH_DEMO_KEY`,
`QSH_DEMO_ADDRESS` and `QSH_WALKTHROUGH_ORIGIN` in the environment - the script is tracked, so it carries none of them.

The steps below remain the reference for what the script does and why, and for what it does not cover
(the clone-verify step is still a manual judgement call).

## The rule: deploy from git, never by copying

Commit, push, then have the server fetch. Copying a working directory to the server ships untracked
files and silently omits directories that are present locally but never committed - which has
happened here, and the failure appears at runtime as a missing module, long after the copy reported
success. Under the rule above, `<branch>` in steps 2 and 3 is `main` after the merge.

    # 1. local: commit and push
    git add -A && git commit && git push -u origin <branch>

    # 2. server: prove the commit stands alone BEFORE touching the live tree
    cd ~/dev && git clone --branch <branch> --depth 1 <repo> clone-verify
    cd clone-verify && ls web/src/components/ src/qsh/models/    # anything missing = incomplete commit

    # 3. server: reset the deploy tree to exactly that commit
    cd "$QSH_DEMO_DIR"
    git fetch origin && git checkout <branch> && git reset --hard origin/<branch>
    git rev-parse --short HEAD                                   # record this; it is the deployed version

Step 2 is the one worth keeping. A fresh clone of the pushed commit is the only check that answers
"does this commit contain everything the build needs", and it costs seconds.

## Demo tier, standalone (this host owns 80 and 443)

    docker compose -p qsh-demo -f docker/docker-compose.demo.yml build web
    SITE_ADDRESS=your-domain.example \
      docker compose -p qsh-demo -f docker/docker-compose.demo.yml up -d web
    docker compose -p qsh-demo -f docker/docker-compose.demo.yml logs -f web

`SITE_ADDRESS` sets the Caddy site address. A bare domain gets automatic Let's Encrypt TLS, which
needs the DNS A record already pointing at the host and both 80 and 443 reachable - 80 is used for
the challenge even though the site ends up on 443.

## Demo tier, behind a reverse proxy that already owns 80 and 443

    docker compose -p qsh-demo \
      -f docker/docker-compose.demo.yml \
      -f docker/docker-compose.demo.behind-proxy.yml \
      build web && \
    docker compose -p qsh-demo \
      -f docker/docker-compose.demo.yml \
      -f docker/docker-compose.demo.behind-proxy.yml \
      up -d web

**Both `-p qsh-demo` and the override are required.** Drop either and the container starts, `docker
ps` reports `Up`, and the site returns 502 - because the container is not on the network the front
proxy resolves names over. Always confirm the network after starting:

    docker inspect -f '{{range $k,$_ := .NetworkSettings.Networks}}{{$k}} {{end}}' qsh-demo-web-1

The container must appear on the front proxy's network, not only on its own compose default. That
network is `PROXY_NETWORK`, which you must set to your proxy's network name, declared `external` in the override, so a
missing network fails the bring-up loudly instead of silently creating an empty one.

**Why the override uses `!override` on the ports list.** The override must publish no host ports, and
a bare `ports: []` does not do that: Compose *appends* override ports to the base list, so 80 and 443
stay bound and the deploy fails with "port is already allocated". `ports: !override []` replaces the
base list instead of merging with it; Compose's merge reference says the tag "allows you to fully
replace an attribute, bypassing the standard merge rules".

**Front proxy site block.** Cross-origin isolation has to survive the proxy, or threaded WASM and
`SharedArrayBuffer` stop working in the browser:

    your-domain.example {
        encode zstd gzip
        reverse_proxy qsh-demo-web-1:80
        header {
            Cross-Origin-Opener-Policy   "same-origin"
            Cross-Origin-Embedder-Policy "require-corp"
            Cross-Origin-Resource-Policy "cross-origin"
        }
    }

These headers must be served on the top-level navigation (`index.html`), not only on the `.wasm`
responses. Apply front-proxy changes with a restart, not a reload: a reload misses edits to a
bind-mounted Caddyfile.

## Full tier (server-side AI, MCP, metrics)

    git clone <repo> qsh && cd qsh
    docker compose -f docker/docker-compose.yml build    # the images: the full AI tier, OpenFHE, Node for MCP
    docker images | grep -E 'docker-(api|web)'            # the freshly built images
    docker compose -f docker/docker-compose.yml up -d    # API with the AI tier, SPA, Prometheus, Grafana, node-exporter
    docker compose -f docker/docker-compose.yml ps       # all services healthy

    #  all on 127.0.0.1: SPA :8080  -  API :8000/api/health  -  Grafana :3000  -  Prometheus :9090  -  node-exporter :9100

    # an end-to-end federated run (writes results/); the real MCP server lives in this image too:
    docker compose -f docker/docker-compose.yml exec api \
      python -m qsh.orchestration.pipeline --usecase medical_fl --out results/

    # the API writes results/ as root through the bind mount; hand the files back before running the tests here:
    docker run --rm -v "$PWD/results:/r" --entrypoint chown docker-api -R "$(id -u):$(id -g)" /r

The full `Dockerfile.api` (Debian-trixie) **bakes in the AI tier** (CPU torch + PennyLane + MedMNIST),
the **live OpenFHE** CKKS backend, and **Node** with the filesystem MCP server installed from `docker/mcp-fs`'s lockfile, so a federated
`medical_fl` run and the MCP server work out of the box. GPU passthrough via the host's
`nvidia-container-toolkit` and the `deploy.resources` GPU block is optional, and alone gives no GPU path: the image installs CPU torch from the lock, a GPU host adds a CUDA build by hand, and no image builds HEonGPU. The ports are env-overridable (`WEB_PORT`, `API_PORT`, `GRAFANA_PORT`,
`PROMETHEUS_PORT`, `NODE_EXPORTER_PORT`). Every one binds to `127.0.0.1` unless `QSH_BIND_ADDRESS` is set (the API's own port stays
on loopback either way). Reaching the stack from another machine also needs that machine's name for it, or the address, in
`QSH_ALLOWED_HOSTS`: the API answers only the hosts listed there, by default the loopback names and `api`, and refuses a
foreign `Origin` (`api/host_guard.py`). Nothing asks for a password, so put a stack opened this way on a trusted network.

## The Python walkthrough

The web image builds `/walkthrough/` in its own stage, with `scripts/build_walkthrough.py`. It needs the network at build time, for Pyodide and its packages, and checks each against the sha256 recorded in `walkthroughs/pyodide-sources.json`. Nothing is added at run time: it is 47 MB of static files.

### On an origin of its own (`QSH_WALKTHROUGH_ORIGIN`)

The walkthrough runs under a looser policy than the app (inline scripts, `'unsafe-eval'`). Set
`QSH_WALKTHROUGH_ORIGIN` to an origin of its own, scheme, host and optional port with no path (the demo uses a
second name for the same box, not recorded here), and the container splits the two:

- a request for that host and port gets the walkthrough at its root, and nothing of the app (an app page there is a 404);
- `/walkthrough/<rest>` on any other host answers 301 to `<origin>/<rest>`, query kept, under the app's policy, so the
  app's origin never sends the walkthrough's;
- unset (the default), nothing changes: the walkthrough is at `/walkthrough/` on the app's origin.

The name must reach the same container before the setting is useful: DNS for it, and on a box behind a front proxy, a
site for it that proxies to the container like the app's name (the demo's front proxy has one, added 2026-11-20, with
the same treatment as the app's: no `Server` header, the isolation headers). `scripts/deploy_demo.sh`
passes the setting to compose and, when it is set, reads the walkthrough's name through the same pinned resolve: its root
under the walkthrough's policy with no Report-Only candidate, an app page there a 404, and the app's `/walkthrough/` a 301
to it. GitHub CI and `scripts/ci_local.sh` step 8b walk the site with the walkthrough on `http://127.0.0.1:4183`, a second
origin on the same port, reached through the app's 301, and also check that without the setting it stays at
`/walkthrough/`.

## Counting page loads by route

Since 2026-12-02 (the owner's choice) the demo's Caddy writes an access log so that the pages people arrive at can be
counted, and keeps no visitor data in it: the filter in `docker/env/Caddyfile.client-only` deletes the client's address
and port, every request header (the User-Agent, cookies and the front proxy's `X-Forwarded-For` included), the TLS
details, the user ID and the response headers, and cuts the query string off the URI, before a line is written. Each
line keeps the time, method, host, path, protocol, status, size and duration. The log is a file in the `caddy_data`
volume (`/data/access/qsh.log`, rolled at 10 MiB, two kept), never stdout, so `docker logs` does not carry it.

`scripts/count_route_visits.py` counts it by host and route: GETs answered 200 or 304 for an app route (no file
extension, outside `/assets/`, `/api/` and `/data/`) within a window, printing counts only, and it stops with status 2 on
a line that still carries an address, a header, TLS details or a query string. These are page loads, not visitors:
moving between pages inside the app does not reach the server, and nothing tells two loads by one person, or a crawler,
apart. To count weekly on the host, as the deploying user, add one cron line (the counts go to `~/qsh-visits/`, mode
700, and are not published):

```bash
( crontab -l; echo '20 3 * * 1 /path/to/checkout/scripts/visits_weekly.sh' ) | crontab -
```

To stop counting, remove the `log access` block from the Caddyfile and redeploy, then delete the log from the volume;
remove the cron line with `crontab -e`. `tests/test_r86_demo_visit_counts.py` holds the filter, the counter and the
weekly script.

## Counting the Agentic AI panel's fetches by country

Since Round 86's batch 27 (the owner's choices of 2026-12-04) the demo can count, by day and by country, the requests
that start the Agentic AI panel, so that the scale of its use from the European Union is known as a fact; it is not a
statement of compliance with anything. What is counted is the site's own share of the panel: Transformers.js and WebLLM
(`/assets/vendor-transformers-*.js`, `/assets/vendor-webllm-*.js`, which only the panel imports) and a WebLLM model
library (`/webllm/<version>/*.wasm`), with page loads (HTML answered 200) as the denominator. The weights come from
Hugging Face and do not reach this server. Only GETs answered 200 count; HEAD, other statuses, the uptime probe's
user agent and any user agent calling itself a bot, crawler or spider do not. `/assets/` is served with an immutable
cache, so a browser's second load fetches nothing: the counts are of fetches not served from a browser cache, a lower
bound, and a fetch starts the panel without showing that a generation finished. Countries come from the client
address's location in DB-IP's IP to Country Lite (CC BY 4.0), which VPNs and proxies move.

How it keeps no visitor data: `docker/docker-compose.eu-usage.yml` mounts `docker/eu-usage/eu-usage.caddy` into the web
container's Caddy, whose site imports it (`import /etc/caddy/eu-usage/*.caddy`, which matches nothing without the
overlay). That snippet adds a second logger, sending each access-log entry as one JSON datagram over UDP to the
collector (`docker/eu-usage/collector.py`); `soft_start` lets Caddy run while the collector is down, and UDP never holds
a request. The collector classifies the entry, looks the address up in memory, adds one to (date, class, country) and
drops the entry: it writes no address, header, path or user agent, only one tab-separated file a day
(`date, class, country, eu, count`, the date in UTC). The Caddyfile trusts private addresses as proxies, strictly, so the
client's address is the one the shared front proxy appended to `X-Forwarded-For` and a forged header cannot replace it
(checked with the image's Caddy, 2.11.9, on 2026-12-04); the route log above deletes that address as before.

The collector fetches the month's database itself, at start and when its copy is a month old, opens it once to prove it
reads, swaps it in, and records where it came from, when and its SHA-256 beside the counts (`country-db.json`); a failed
fetch keeps the copy it has. Every report from these counts carries the attribution: IP Geolocation by DB-IP
(https://db-ip.com). Counts below 5 are not published. `scripts/deploy_demo.sh` adds the overlay when
`QSH_EU_USAGE_OUT_DIR` names an absolute private directory on the host, and leaves it out otherwise. By hand, as the
deploying user:

```bash
mkdir -m 700 -p ~/qsh-eu-usage
EU_USAGE_OUT_DIR=~/qsh-eu-usage EU_USAGE_UID=$(id -u) EU_USAGE_GID=$(id -g) docker compose -p qsh-demo \
  -f docker/docker-compose.demo.yml -f docker/docker-compose.demo.behind-proxy.yml -f docker/docker-compose.eu-usage.yml \
  up -d --build
```

To read the counts, copy the day files out of the private directory and run
`python scripts/eu_usage_report.py <dir> [--from YYYY-MM-DD] [--to YYYY-MM-DD]`: it prints, per class, the fetches from
the European Union and from elsewhere with the EU's share, the EU countries the panel's fetches came from, and the
attribution; a count below 5, and a share computed from one, reads "fewer than 5" unless `--all` is given, for the
owner's own reading. It stops on a row that is not the collector's shape or holds anything shaped like an address
(`tests/test_eu_usage_report.py`).

To stop, bring the stack up again without the overlay (the snippet is then not mounted and the logger is gone) and
remove the `eu-usage` container; delete the counts directory. `tests/test_eu_usage_collector.py` holds the classification,
the exclusions, the output (scanned for anything shaped like an address), the database's refresh and the deployment
files.

## Verify the deploy, in this order

Order matters. The first command says what the server sends; it says nothing about what a browser
tab is running.

    # 1. which bundle does the server serve, and does it contain the change?
    curl -s https://your-domain.example/ | grep -o '/assets/index-[A-Za-z0-9_-]*\.js'
    curl -s https://your-domain.example/assets/index-<hash>.js | grep -c "<a string literal you added>"

Grep for a **string literal**. Function names are minified, so only literals survive the build.

    # 2. then cache-bust the tab and confirm which bundle it actually loaded
    #    open https://your-domain.example/?cb=<timestamp>
    document.querySelectorAll('script[src]')

    # 3. in the browser, at that origin:
    crossOriginIsolated        // -> true
    typeof SharedArrayBuffer   // -> "function"

    # 4. the site under its Content-Security-Policy (Round 86): every page, tab, run and action, every worker attached
    cd web && npm run check:csp -- https://your-domain.example

    # 5. the walk (Round 86, 2026-12-02): every run and result read, every tab, section, scroll step and chart readout
    cd web && npm run walk -- https://your-domain.example

    # 6. the links: every external link the pages carry, and whether it answers
    cd web && npm run links -- https://your-domain.example

Step 5 (`web/scripts/live_walk.mjs`) reads what step 4 only presses. Each use case is run to its last stage; the event
log, the metrics table and every published model's re-score are read; each card that appears only after a run (the
medical aggregation, the genomics threshold sum) is pressed after it and its added lines read, and so is every other button that runs or loads something, on every tab; the QCNN under CKKS must
give the circuit's class in the clear and the medical encoder card must keep all six choices within its bound with no
decision changed. Then every page has each tab clicked and read, every collapsible section opened and read, the page
scrolled from top to bottom, every chart that offers a keyboard readout moved with the arrow keys and its readout read,
and every table cell read; a value reading NaN, undefined, Infinity or `[object Object]`, a console error or uncaught
exception, a CSP report, a request other than GET or HEAD, or a run reaching a host other than the site, the Hub and its
CDN fails it. The gate runs it on the client-only build (step 8b, after the CSP walk). Its first run found a real
defect: a chart in a model tab that the Models panel keeps mounted while hidden threw on the arrow keys, which
`ChartReadout` now prevents by mounting the chart again once its box has a width. Step 6 (`web/scripts/check_links.mjs`)
is read, not enforced: other sites go down and some refuse a script, so a refused link is opened by hand.
`web/scripts/walk_targets.mjs` holds the pages and buttons both walks use: when a page gains a button or a use case, it
is added there, and `tests/test_r86_walk_targets.py` fails until it is.

Step 4 reads what the policy blocks, which the server's headers alone cannot say: a source the policy misses breaks a
feature rather than logging a warning, since the policy is enforced. `scripts/ci_local.sh` runs the same check (step
8b) against the client-only build served by the image's own Caddy and Caddyfile. A WebGPU path runs only where a
browser has an adapter, which headless Chrome here does not, so a change to it is read in a browser that has one.

`scripts/deploy_demo.sh` itself asserts the headers on every deploy, through the same pinned resolve as the bundle:
both policies (the app's and the walkthrough's), a Report-Only candidate while one is pending (and none when none is), HSTS, `nosniff`, the referrer policy,
COOP, COEP and CORP, each as `docker/env/Caddyfile.client-only` in the checkout writes it, so a Caddyfile change that
dropped one fails the deploy instead of shipping. GitHub CI runs the CSP walk too, offline, and also requires a
policy without `'wasm-unsafe-eval'` to fail it. The agent panel's engines download hundreds of megabytes, so the
walk does not press their run button: read them by hand in a browser with WebGPU after a change to how they load,
with a buffered `ReportingObserver` (`new ReportingObserver(cb, { types: ['csp-violation'], buffered: true })`),
which also returns what was reported before it was created.

**Changing the policy: Report-Only first** (the owner's rule of 2026-11-20). A change to the enforced policy is
never made in place. It is sent first as the `Content-Security-Policy-Report-Only` candidate beside the policy in
force, in both Caddyfiles and `web/public/_headers` (`tests/test_r86_security_headers.py` holds them equal). Then
it is deployed, and step 4 lists what the candidate would block without failing on it. The paths only a button
press reaches, the agent's engines, are read by hand under it with the buffered `ReportingObserver`. Only when
both are clean does the candidate replace the enforced policy. The previous numbering's PR #71 (2026-11-20) is why: a `blob:` import that only the
agent's run button reaches broke under the enforced policy, and was found after the deploy.
The first use: `style-src 'self'`, enforced on 2026-11-20 once the candidate reported nothing on the deployed
site's walk and under both agent engines (after the loading placeholder's style attributes had moved to
`/placeholder.css`). No candidate is pending.

The headers reach every page and file the container serves, and its `/api` and `/metrics` 404s. A missing
file's 404 is Caddy's own error response, which Caddy writes past the deferred header blocks: until 2026-11-20
it carried none of them and did carry `Server: Caddy`. The Caddyfiles' `handle_errors` now gives error responses
the six static headers, no `Server` and the same empty body, with no policy, since there is no body to
restrict; the deploy reads a missing file's 404 for them.

Skipping step 2 has produced a false negative here: after a deploy, navigating to the same URL
re-served the cached bundle, so a working fix looked broken. The failure is asymmetric - a stale tab
makes a good fix look bad, you change it again, and the second change is the one that ships
unverified.

Full browser acceptance criteria live in the project's browser verification checklist, which is maintained privately and is not part of this repository - it carries the acceptance criteria and the internal failure history. The deploy procedure is this file and `scripts/deploy_demo.sh`. What each deploy walk measured is recorded in `deliverable-verification.md`, and the lessons in `verification-log.md`; both ARE published.

## When TLS or the proxy misbehaves

    docker logs caddy --since 10m 2>&1 | grep -iE 'certificate|obtain|acme|challenge|error|rate'
    curl -vI https://your-domain.example 2>&1 | head -20    # 'curl -s' HIDES the real TLS error
    docker exec caddy wget -qO- http://qsh-demo-web-1/ | head -c 80   # upstream reachable?

Note the middle line: `-s` suppresses exactly the error you are looking for.


---

## Deployment tiers

Host-specific deployment - the port-collision workaround, the shared-proxy override and the
public-demo profile - is in the sections above.

- **Full deployment (federated learning + inference)** - the image build, the server start and a
  federated run are under [Full tier](#full-tier-server-side-ai-mcp-metrics) above.
- **Client-side build (implementation capability)**: the SPA also builds **fully client-side** - every
  computation runs in the browser (real CKKS FHE + a Polytune garbled-circuit 2PC, ONNX inference, a
  simulated BB84 channel, PSI / SHAP / QFL), with **zero `/api` compute**. In this mode the system needs **neither the backend
  FHE/MPC compute path nor the frontend FHE/MPC backend-selectors** - the client owns both - so it requires
  no GPU and no server-side ML. The same pages and buttons work in both modes, with two differences: the DeFi lending page exists only in the client-only build, and the FHE backend is selectable only in the full deployment.
- **Monitoring**: see [`monitoring/README.md`](../monitoring/README.md) (Prometheus + Grafana for the local
  full deployment; Zabbix dropped as redundant).
