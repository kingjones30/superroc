#!/usr/bin/env python3
"""The orchestrator from the OpenAI client: pip install openai, then ./openai_client.py

Three ways, from the least change to the most control. SUPERROC_URL, SUPERROC_MODEL and SUPERROC_API_KEY change the
server, the model and the key.
"""

import os

from openai import OpenAI

client = OpenAI(base_url=os.environ.get("SUPERROC_URL", "http://127.0.0.1:8080") + "/v1",
                api_key=os.environ.get("SUPERROC_API_KEY", "none"))
model = os.environ.get("SUPERROC_MODEL") or client.models.list().data[0].id
# A thought counts against max_tokens. The limits below are for the text alone.
no_thought = {"enable_thinking": False}

print("== 1. Only the model name changes: the model may hand parts of its work to workers.")
reply = client.chat.completions.create(
    model=model + ":team",
    max_tokens=800, extra_body=no_thought,
    messages=[{"role": "user", "content": "Compare rail, road and canal for moving 20 tons of grain over 300 km: "
                                          "one short paragraph for each, then a recommendation."}],
)
print(reply.choices[0].message.content)
work = (reply.usage.model_extra or {}).get("orchestration") or {}
print("(workers: %d)" % work.get("workers", 0))

print("== 2. Several drafts of one reply, written side by side. The prompt is read once.")
drafts = client.chat.completions.create(
    model=model, n=3, temperature=0.8, max_tokens=60, extra_body=no_thought,
    messages=[{"role": "user", "content": "A name and a slogan for a bicycle repair shop, in one line."}],
)
for draft in drafts.choices:
    print("%d: %s" % (draft.index + 1, draft.message.content))

print("== 3. A plan of your own, through the same client.")
result = client.post("/orchestrations", cast_to=object, body={
    "model": model,
    "max_tokens": 200,
    **no_thought,
    "tasks": [
        # Four candidates; the model then judges which one is best.
        {"id": "title", "prompt": "A title for a talk about old bicycles.", "best_of": 4, "temperature": 0.9},
        {"id": "text", "prompt": "Write two sentences that announce the talk \"{{title}}\"."},
    ],
})
print(result["status"], "-", result["output"])
