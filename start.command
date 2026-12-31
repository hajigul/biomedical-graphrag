#!/bin/bash
# Double-click this file in Finder to start the service and open it in your
# browser. A Terminal window appears and shows the log; closing it stops the
# server. Nothing needs to be typed.
cd "$(dirname "$0")" || exit 1

PORT=8000

printf '\n  Biomedical GraphRAG\n  -------------------\n\n'

if [ ! -x .venv/bin/biograph ]; then
  echo "  The project is not installed yet."
  echo "  Open Terminal in this folder and run:  make setup"
  echo
  read -r -p "  Press Return to close."
  exit 1
fi

# If it is already running, just open the browser again.
if curl -s -o /dev/null --max-time 2 "http://127.0.0.1:$PORT/api/health"; then
  echo "  Already running - opening the browser."
  open "http://127.0.0.1:$PORT"
  exit 0
fi

echo "  Starting the server (the graph takes a few seconds to load)..."
.venv/bin/biograph serve --port "$PORT" &
SERVER_PID=$!
trap 'kill $SERVER_PID 2>/dev/null' EXIT INT TERM

for _ in $(seq 1 90); do
  if curl -s -o /dev/null --max-time 2 "http://127.0.0.1:$PORT/api/health"; then
    echo "  Ready. Opening http://127.0.0.1:$PORT"
    open "http://127.0.0.1:$PORT"
    break
  fi
  sleep 1
done

echo
echo "  Leave this window open while you use the app."
echo "  To stop: close this window, or press Control-C."
echo
wait $SERVER_PID
