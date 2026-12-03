#!/usr/bin/env bash
# Keep the demo app running on the server: start it, and start it again whenever it stops.
#     bash app/serve.sh [port]          (default 8501; open http://<server address>:<port>)
# On the server it runs in the tmux session "demo_app", started after every reboot by
# outputs/jobs/autostart.sh (cron @reboot). Restart it after pulling new code with:
#     pkill -f "streamlit run app/main.py"      (this loop starts it again within 5 s)
# Stop it for good with:
#     tmux kill-session -t demo_app
cd "$(dirname "$0")/.." || exit 1
PORT="${1:-8501}"
while true; do
  echo "== $(date -Is) starting the demo app on port $PORT"
  .venv/bin/streamlit run app/main.py --server.address 0.0.0.0 --server.port "$PORT" --server.headless true
  echo "== $(date -Is) the app stopped (exit $?); starting it again in 5 s"
  sleep 5
done
