#!/bin/zsh
# Double-click in Finder: starts the dashboard if needed and opens it in the browser.
"${0:A:h}/dashboard.sh" start && open "http://localhost:${WORKER_DASHBOARD_PORT:-4777}"
