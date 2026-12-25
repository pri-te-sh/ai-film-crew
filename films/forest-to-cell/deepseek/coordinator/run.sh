#!/bin/zsh
# One DeepSeek turn through the DeepSeek Harness, model from Ollama cloud. Every turn is saved as coordinator/NAME.jsonl.
# run.sh NAME PROMPTFILE [SESSION_ID]     start a thread, or continue one
# run.sh --inbox SESSION_ID               deliver what the person wrote on the dashboard (http://localhost:4777)
# Refuses while that thread is working, or while a message from the person is waiting for it.
cd "${0:A:h}/.."; C=coordinator; S=""
turn() { # NAME PROMPTFILE [SESSION]
  date +%s > $C/$1.start; [ "$2" -ef "$C/$1.txt" ] || cp $2 $C/$1.txt
  taskpolicy -b "$D" headless --patch $C/dsh-patch.yml --json --permission-mode workspace-write --approval-policy never ${3:+--session-id} ${3:+$3} - < $C/$1.txt 2> $C/$1.err \
    | python3 -u -c 'import sys,json,time
for l in sys.stdin:
    try: l=json.dumps(dict(json.loads(l),at=round(time.time(),1)))+"\n"
    except ValueError: pass
    sys.stdout.write(l); sys.stdout.flush()' > $C/$1.jsonl
  echo "exit ${pipestatus[1]} after $(( $(date +%s) - $(cat $C/$1.start) )) s" >> $C/$1.err
  S=$(head -1 $C/$1.jsonl | python3 -c 'import sys,json; print(json.loads(sys.stdin.readline())["sessionId"])' 2>/dev/null)
}
busy() { for f in $C/*.start(N); do b=${f:r}; grep -q "^exit" $b.err 2>/dev/null || { head -1 $b.jsonl 2>/dev/null | grep -q "$1" && return 0; }; done; return 1; }
export OLLAMA_LOCAL_API_KEY=ollama DSH_TELEMETRY_MODE=DISABLED
D="/Applications/DeepSeek Harness.app/Contents/Resources/runtime/cli/bin/dsh"
R="$HOME/Library/Application Support/worker-dashboard/harness-roots.txt"; mkdir -p "${R:h}"; grep -qxF "$PWD" "$R" 2>/dev/null || echo "$PWD" >> "$R"
if [ "$1" = --inbox ]; then S=$2; busy $S && exit 3
else
  if [ -n "$3" ]; then
    busy $3 && { echo "REFUSED: $3 is working"; exit 3; }
    [ -s $C/inbox/$3.txt ] && { echo "REFUSED: message from the person waiting:"; cat $C/inbox/$3.txt; exit 4; }
  fi
  turn $1 $2 $3
fi
while [ -n "$S" ] && [ -s $C/inbox/$S.txt ]; do n=msg_$(date +%H%M%S); mv $C/inbox/$S.txt $C/$n.txt; turn $n $C/$n.txt $S; done
