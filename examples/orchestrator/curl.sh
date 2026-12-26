#!/usr/bin/env bash
# Three readers of one report and a fourth who sums up. Needs bash and curl.
#
#   ./curl.sh
#   SUPERROC_URL=http://192.0.2.7:8080 SUPERROC_MODEL=my-model ./curl.sh
set -euo pipefail

URL=${SUPERROC_URL:-http://127.0.0.1:8080}
AUTH="Authorization: Bearer ${SUPERROC_API_KEY:-none}" # ignored by a server without --api-key
MODEL=${SUPERROC_MODEL:-$(curl -fsS -H "$AUTH" "$URL/v1/models" | sed 's/^[^[]*\[{[^}]*"id":"\([^"]*\)".*/\1/')}

# "messages" is what every task knows: it is read once, however many tasks there are.
# A thought would count against "max_tokens": leave room for it, or turn it off as here.
# {{cause}} stands for the result of the task "cause". The summary waits for the tasks it names.
PLAN=$(cat <<JSON
{
  "model": "$MODEL",
  "max_tokens": 300,
  "enable_thinking": false,
  "messages": [
    {"role": "system", "content": "Answer in at most three sentences."},
    {"role": "user", "content": "Report: at 09:40 the shop stopped taking orders. The disk of the database was full, because the nightly clean-up had not run since the update on Monday. At 10:15 we deleted old logs by hand and the shop came back. 212 customers saw an error page."}
  ],
  "tasks": [
    {"id": "cause", "prompt": "What was the cause, and what was only a symptom?"},
    {"id": "damage", "prompt": "Who was affected, and for how long?"},
    {"id": "next", "prompt": "Name the two steps that prevent this next time."}
  ],
  "final": {"prompt": "Write a note to the customers. Use this:\n{{cause}}\n{{damage}}\n{{next}}"}
}
JSON
)

echo "== One reply when all is done. The note is in \"output\"."
curl -fsS "$URL/v1/orchestrations" -H "$AUTH" -H 'Content-Type: application/json' -d "$PLAN"

echo
echo "== The same plan as a stream of events, as the tasks write."
curl -fsSN "$URL/v1/orchestrations" -H "$AUTH" -H 'Content-Type: application/json' -d "{\"stream\": true,${PLAN#\{}"
