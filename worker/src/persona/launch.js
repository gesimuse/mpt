/**
 * A new account's launch batch (2026-12-08): the user copied accounts like @lennoxrowan6 that put
 * 20+ short clips up at once on a fresh TikTok. Buffer's free plan holds only 10 scheduled posts
 * per channel, so the rest wait here (KV launch:<account>) and go out "share now" from the cron
 * once their time has come, a few per run, and again later if Buffer still refuses.
 *
 *   POST /persona/admin/launch?account=<buffer account>   body: [{clip, url, text, due (ISO)}]
 *   GET  /persona/admin/launch?account=<buffer account>   what was sent
 *
 * The account's Buffer API key: KV buffertoken:<account> (POST /persona/admin/buffer-token?slug=<account>).
 */

const API = "https://api.buffer.com";
const CREATE = `mutation($input: CreatePostInput!) { createPost(input: $input) { __typename
  ... on PostActionSuccess { post { id status } }
  ... on InvalidInputError { message } ... on UnexpectedError { message } ... on LimitReachedError { message }
  ... on UnauthorizedError { message } ... on NotFoundError { message } } }`;

export async function save(env, account, items) {
  await env.PERSONA.put(`launch:${account}`, JSON.stringify(items));
  const list = new Set(JSON.parse((await env.PERSONA.get("launch:accounts")) || "[]"));
  list.add(account);
  await env.PERSONA.put("launch:accounts", JSON.stringify([...list]));
}

export async function get(env, account) {
  return JSON.parse((await env.PERSONA.get(`launch:${account}`)) || "[]");
}

/** From the cron: due posts go out now, up to `max` per account per run. */
export async function run(env, max = 10) {
  for (const account of JSON.parse((await env.PERSONA.get("launch:accounts")) || "[]")) {
    const items = await get(env, account);
    const token = await env.PERSONA.get(`buffertoken:${account}`);
    let sent = 0, changed = false;
    for (const it of items) {
      if (it.post || (it.tries || 0) >= 6 || Date.parse(it.due) > Date.now() || sent >= max || !token) continue;
      changed = true;
      it.tries = (it.tries || 0) + 1;
      try {
        const r = await fetch(API, {
          method: "POST",
          headers: { Authorization: `Bearer ${token}`, "content-type": "application/json" },
          body: JSON.stringify({ query: CREATE, variables: { input: {
            channelId: it.channel, text: it.text, assets: [{ video: { url: it.url } }],
            metadata: { tiktok: { title: it.text.slice(0, 90), isAiGenerated: true } }, aiAssisted: true,
            schedulingType: "automatic", mode: "shareNow",
          } } }),
        });
        const d = await r.json();
        const res = d.data?.createPost || {};
        if (res.__typename === "PostActionSuccess") {
          it.post = res.post.id; it.sent_at = new Date().toISOString(); sent++;
        } else {
          it.error = (res.message || JSON.stringify(d.errors || d)).slice(0, 200);
          if (res.__typename === "LimitReachedError") break;  // the queue is full: next run
        }
      } catch (e) {
        it.error = String(e).slice(0, 200);
      }
    }
    if (changed) await env.PERSONA.put(`launch:${account}`, JSON.stringify(items));
  }
}
