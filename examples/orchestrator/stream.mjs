#!/usr/bin/env node
// Two opinions side by side and a decision, with fetch. Runs in Node 18 or newer without any package; `events` works in a
// browser too (start the server with --cors-origin for a page of another origin).
//
//   node stream.mjs "Should a small team write its own login?"
//
// SUPERROC_URL, SUPERROC_MODEL and SUPERROC_API_KEY change the server, the model and the key.

const url = process.env.SUPERROC_URL ?? 'http://127.0.0.1:8080';
const headers = {
  'Content-Type': 'application/json',
  Authorization: `Bearer ${process.env.SUPERROC_API_KEY ?? 'none'}`,
};

/** The events of a streamed reply: {name, data}. */
async function* events(response) {
  let rest = '';
  const decoder = new TextDecoder();
  for await (const bytes of response.body) {
    rest += decoder.decode(bytes, {stream: true});
    const blocks = rest.split('\n\n');
    rest = blocks.pop();
    for (const block of blocks) {
      const name = block.match(/^event: (.*)$/m)?.[1];
      const data = block.match(/^data: (.*)$/m)?.[1];
      if (name && data) yield {name, data: JSON.parse(data)};
    }
  }
}

const question = process.argv[2] ?? 'Should a small team write its own login?';
const models = await (await fetch(`${url}/v1/models`, {headers})).json();
const response = await fetch(`${url}/v1/orchestrations`, {
  method: 'POST',
  headers,
  // A client that goes away stops the work: abort this signal to cancel the plan.
  signal: AbortSignal.timeout(10 * 60 * 1000),
  body: JSON.stringify({
    model: process.env.SUPERROC_MODEL ?? models.data[0].id,
    stream: true,
    max_tokens: 400,
    enable_thinking: false, // a thought would count against max_tokens
    messages: [{role: 'user', content: question}],
    tasks: [
      {id: 'for', prompt: 'Give the two strongest reasons for it, one sentence each.'},
      {id: 'against', prompt: 'Give the two strongest reasons against it, one sentence each.'},
    ],
    final: {prompt: 'Decide, in two sentences.\nFor:\n{{for}}\nAgainst:\n{{against}}'},
  }),
});
if (!response.ok) throw new Error((await response.json()).error.message);

for await (const {name, data} of events(response)) {
  if (name === 'task.started') console.log(`[${data.task} starts]`);
  if (name === 'task.completed' && data.task !== 'final') console.log(`[${data.task}] ${data.result.content}`);
  if (name === 'task.failed' || name === 'task.skipped') console.log(`[${data.task}: ${name.slice(5)}] ${data.error.message}`);
  if (name === 'output.delta') process.stdout.write(data.delta); // the decision, word by word
  if (name === 'orchestration.completed') console.log(`\n[${data.status} after ${data.usage.orchestration.wall_ms} ms]`);
}
