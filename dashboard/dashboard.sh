#!/bin/zsh
# usage: dashboard.sh start | stop [force] | status
cd "${0:A:h}"
PORT=${WORKER_DASHBOARD_PORT:-4777}
URL="http://localhost:$PORT"
LOGS="$HOME/Library/Logs/worker-dashboard.log"
running() { curl -fs -m 5 -o /dev/null "$URL/style.css"; }
case "${1:-start}" in
  start)
    if ! running; then
      # Its own session, so it keeps going after the terminal or Claude session that started it ends.
      /usr/bin/python3 -B -c 'import os,sys
if os.fork(): os._exit(0)
os.setsid()
os.execv("/usr/bin/python3", ["/usr/bin/python3", "-B", os.path.abspath("server.py")])' </dev/null >"$LOGS" 2>&1
      for i in {1..20}; do running && break; sleep 0.25; done
    fi
    running && echo "Dashboard is running: $URL" || { echo "It did not start. See $LOGS"; exit 1; } ;;
  stop)
    # Threads started from the dashboard run inside it, so stopping it cuts them off.
    if curl -fs -m 5 "$URL/api/state" | grep -qE '"driving": [1-9]' && [[ "$2" != force ]]; then
      echo "A thread started from the dashboard is still working. Wait for it, or run: dashboard.sh stop force"; exit 1
    fi
    pkill -f "$PWD/server.py" && echo "Stopped" || echo "It was not running" ;;
  status)
    running && echo "Running: $URL" || echo "Not running" ;;
esac
