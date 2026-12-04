/**
 * The caption and hashtags of every 👍-published post, per platform.
 *
 * Every post gets a real caption: the scene's own (written with the photo), else
 * Workers AI writes one from what is in the post, else a template from the scene
 * -- never empty, never a lone emoji.
 *
 * Hashtags (5 per platform, #aigenerated always the last) come from three
 * pools -- her core tags (persona entry core_tags, else written once from her
 * bible and cached), tags for this post's scene, and a hand-kept trending list
 * (KV trend_tags:<slug>; TikTok's trending API needs a logged-in browser, see
 * trends.py) -- and are ranked by what has worked for HER: learn() scores each
 * tag from Buffer's numbers for the posts it was on, 48h after posting, against
 * her usual post on that platform. Each post keeps one slot for a tag not tried
 * yet, so new tags keep getting tested.
 */

// llama-3.1-8b-instruct was retired 2026-05-30 (every call failed: "5028 ... deprecated"),
// so scenes and captions had been falling back to templates. Mistral Small 3.1 wrote
// the most specific captions and tags in a 2026-10-10 comparison.
const MODEL = "@cf/mistralai/mistral-small-3.1-24b-instruct";
const text = (r) => (typeof r.response === "string" ? r.response : JSON.stringify(r.response || ""));
const PER_POST = 5;
const ALWAYS = "aigenerated";

const clean = (t) => String(t).toLowerCase().replace(/^#/, "").replace(/[^a-z0-9_]/g, "");
const pick = (a) => a[Math.floor(Math.random() * a.length)];

export async function ask(env, prompt, maxTokens = 400, model = MODEL) {
  const r = await env.AI.run(model, { messages: [{ role: "user", content: prompt }], max_tokens: maxTokens, temperature: 0.8 });
  const m = /\{[\s\S]*\}/.exec(text(r));
  if (!m) throw new Error("no JSON");
  return JSON.parse(m[0].replace(/,\s*([\]}])/g, "$1"));
}

function describe(item) {
  const s = item.scene || {};
  // 🎙 A talk: what she says is what the caption is about.
  if (item.talk || s.talk) return `a short podcast-style video of her talking about ${item.topic || s.topic || "dating"}; she says: "${item.line || s.talk}"`;
  if (s.setting) return `a ${item.kind === "video" ? "short video" : "photo"} of her: ${s.setting}, wearing ${s.outfit || "an outfit"}, ${s.action || ""}, mood ${s.mood || ""}`;
  // A trend remake's heard words are often song lyrics (2026-12-04: a rap line gave Lena a caption
  // about AK-47s and promethazine): never quoted.
  if (item.recreate) return "a short video of her doing a popular TikTok trend";
  return `a ${item.kind === "video" ? "short video" : "photo"} of her`;
}

function okCaption(t) {
  const s = String(t || "").trim();
  return s.length >= 8 && s.length <= 220 && !s.includes("#") && /[a-z]/i.test(s) ? s : "";
}

function templateCaption(item) {
  const place = item.scene?.setting;
  if (place) return pick([`${place} kind of day ✨`, `Caught the light at ${place} 🌅`, `Soft mood, ${place} 💫`,
                          `Me, ${place}, nothing else 🤍`, `Saving this ${place} moment 📸`]);
  if (item.recreate) return pick(["Couldn't resist this trend 😏", "Tried this one, rate it 1-10 👀", "Doing it my way ✨"]);
  return pick(["Just me being me ✨", "Feeling this one 💫", "A little moment for you 🤍"]);
}

/** {caption, tiktok, tags}: the post's caption, a TikTok version with search words, scene tags. */
/**
 * {caption, tiktok, alt, tags}. Instagram 2026 (research 2026-10-16): the caption is
 * what its search reads -- the first line works as the post's title, so it names
 * the place/look/vibe in words people search for, inside a sentence, not a keyword
 * list; then one line in her voice; at most a light, natural question (comments and
 * sends are what get a post shown to non-followers, but explicit "like/comment/
 * follow/share" asks are engagement bait, which Instagram demotes). Alt text is read
 * too.
 */
// Openers her feed wore out (2026-10-23: a third of her captions began like these).
const STALE = /^\s*(sun'?s out|summer (vibes|nights)|who'?s (ready|joining)|just another|new city, new vibes)/i;

/** 🎙 A talk's caption: about what she says, not a place or an outfit (Gia's first got
 * "Fall vibes in a cozy sweater", 2026-10-27). */
async function writeTalk(env, b, item) {
  const line = item.line || item.scene?.talk || "";
  const topic = item.topic || item.scene?.topic || "relationships";
  // The viral source's own description: its style and its hashtags are what worked.
  const desc = String(item.source_desc || "");
  const brand = clean(item.source_account || "").replace(/_/g, "");
  const srcTags = [...desc.matchAll(/#([\p{L}\p{N}_]+)/gu)].map((m) => clean(m[1]))
    .filter((t) => t.length >= 3 && !(brand && (t.includes(brand) || brand.includes(t))));
  const example = desc.replace(/#[\p{L}\p{N}_]+/gu, "").replace(/\s+/g, " ").trim();
  // Ends on a real question to the viewer (2026-11-12: 0 comments on 40 talks), never "comment below".
  const prompt = `${b.name} says this in a short podcast-style video about ${topic}:\n"${line}"\n` +
    (example ? `A viral TikTok with the same idea was captioned: "${example.slice(0, 300)}" -- write in that same ` +
               `style, length and punctuation (not its words).\n` : "") +
    `Return ONLY JSON: {"caption": "one short line that makes people stop and relate: the idea of what she says in ` +
    `other words, 8-20 words, 0-1 emoji, no hashtags, ending with a short honest question to the man watching about his own ` +
    `dating life (e.g. \"Be honest, have you done this?\", \"Guys, did you know this?\"); ` +
    `never ask to like/comment/follow/share/save", ` +
    `"tags": ["6 lowercase hashtags people search for this idea (e.g. datingadviceformen, datingtips, relationshipadvice, ` +
    `menadvice), no # sign"]}`;
  for (let attempt = 0; attempt < 3; attempt++) {
    try {
      const d = await ask(env, prompt, 250);
      const caption = okCaption(d.caption);
      if (!caption || BAIT.test(caption)) continue;
      const own = (Array.isArray(d.tags) ? d.tags : []).map(clean).filter((t) => t.length >= 3);
      // Its source's hashtags first (up to 3), then ours.
      const tags = [...new Set([...srcTags.slice(0, 3), ...own])].slice(0, 8);
      return { caption, tiktok: caption, alt: `${b.name} talking on a podcast about ${topic}`, tags, talk: true };
    } catch (e) {
      console.log("talk caption failed", String(e).slice(0, 120));
    }
  }
  const caption = okCaption(line.split(/(?<=[.!?])\s/)[0]) || `${b.name} on ${topic}`;
  return { caption, tiktok: caption, alt: `${b.name} talking about ${topic}`,
           tags: [...new Set([...srcTags.slice(0, 3), "relationshipadvice", "mindset", "podcast"])], talk: true };
}

async function write(env, b, item, recent = []) {
  if (item.talk || item.scene?.talk) return writeTalk(env, b, item);
  const month = new Date().toLocaleString("en-GB", { month: "long", timeZone: "Europe/Prague" });
  const prompt = `You write Instagram posts for ${b.name}, a ${b.age}-year-old fictional social-media persona from ${b.home_city}.
Personality: ${b.personality}. It is ${month} now.
${recent.length ? `Her last captions began like this -- start differently, with new words:\n${recent.map((r) => `- ${r}`).join("\n")}\n` : ""}
The post: ${describe(item)}.${item.caption ? `\nA draft caption: "${item.caption}"` : ""}
Return ONLY JSON:
{"caption": "first line: a hook that names THIS post's own place, outfit or vibe in words people actually search for, then one short flirty line in her voice, optionally ending with a light, natural question. 12-30 words, 1-2 emojis, no hashtags. Never ask people to like, comment, follow, share or tag.",
 "tiktok": "the same caption with a few more searchable words, max 35 words, no hashtags",
 "alt": "plain alt text describing the image for search: who, wearing what, where, light. 10-18 words, no emojis",
 "tags": ["6 specific lowercase hashtags for THIS post's place, outfit and mood, no # sign, no generic tags like love or instagood"]}`;
  for (let attempt = 0; attempt < 3; attempt++) {
    try {
      const d = await ask(env, prompt);
      const caption = okCaption(d.caption) || okCaption(item.caption);
      if (!caption || BAIT.test(caption) || STALE.test(caption)) continue;
      return { caption, tiktok: okCaption(d.tiktok) || caption, alt: String(d.alt || "").slice(0, 200),
               tags: (Array.isArray(d.tags) ? d.tags : []).map(clean).filter((t) => t.length >= 3).slice(0, 8) };
    } catch (e) {
      console.log("caption writing failed", String(e).slice(0, 120));
    }
  }
  const caption = okCaption(item.caption) || templateCaption(item);
  return { caption, tiktok: caption, alt: describe(item).slice(0, 200), tags: (item.tags || []).map(clean) };
}

// Engagement bait Instagram demotes.
const BAIT = /\b(like|comment|follow|share|tag|save)\s+(this|if|below|me|for|a friend|someone)\b|\blink in bio\b/i;

/** Her core tags: the persona entry's core_tags, else written once from her bible. */
async function coreTags(env, p, b) {
  if (p.core_tags?.length) return p.core_tags.map(clean);
  const cached = await env.PERSONA.get(`coretags:${p.slug}`);
  if (cached) return JSON.parse(cached);
  let tags = [];
  try {
    const d = await ask(env, `List 6 hashtags (lowercase, no # sign) that describe the niche of ${b.name}, a fictional ` +
      `glam Instagram/TikTok model persona: ${b.personality}; style: ${(b.style || []).join(", ")}; based in ${b.home_city}. ` +
      `Specific to her niche, not generic like love or instagood. Return ONLY JSON: {"tags": [...]}`);
    tags = (d.tags || []).map(clean).filter((t) => t.length >= 3).slice(0, 6);
  } catch (e) {
    console.log("core tags failed", String(e).slice(0, 120));
  }
  if (!tags.length) tags = ["model", "fashion", "ootd", "glam"];
  await env.PERSONA.put(`coretags:${p.slug}`, JSON.stringify(tags));
  return tags;
}

/** Rank by her results: mean log-lift with a small bonus for few trials; untried tags get a prior. */
function score(stats, tag, prior) {
  const s = stats[tag];
  if (!s || s.n < 2) return prior + 0.3;
  return s.sum / s.n + 0.3 / Math.sqrt(s.n);
}

function choose(stats, pools) {
  const prior = { scene: 0.15, trend: 0.2, core: 0.1 };
  const cands = new Map();
  for (const [kind, tags] of Object.entries(pools)) {
    for (const t of tags) if (t && t !== ALWAYS && !cands.has(t)) cands.set(t, kind);
  }
  const ranked = [...cands.entries()].map(([t, kind]) => ({ t, kind, s: score(stats, t, prior[kind]) }))
    .sort((a, b) => b.s - a.s);
  const out = [];
  // One tag for this post's own scene, so the tags always fit the post.
  const scene = ranked.find((r) => r.kind === "scene");
  if (scene) out.push(scene.t);
  // One slot for a tag not tried yet.
  const untried = ranked.filter((r) => !stats[r.t] && !out.includes(r.t));
  if (untried.length) out.push(pick(untried).t);
  for (const r of ranked) {
    if (out.length >= PER_POST - 1) break;
    if (!out.includes(r.t)) out.push(r.t);
  }
  // The AI label always last.
  return [...out, ALWAYS];
}

/**
 * {instagram: {text, tags}, tiktok: {text, tags}} for one post. `state.hashtags`
 * holds her per-platform tag scores.
 */
export async function forPost(env, p, b, state, item) {
  const recent = (state.publish || []).slice(-10).map((j) => String(j.caption || "").split("\n")[0].split(/\s+/).slice(0, 6).join(" ")).filter(Boolean);
  const w = await write(env, b, item, recent);
  const core = await coreTags(env, p, b);
  const trend = JSON.parse((await env.PERSONA.get(`trend_tags:${p.slug}`)) || "[]").map(clean);
  const stats = state.hashtags || {};
  const out = { alt: w.alt };
  for (const platform of ["instagram", "tiktok"]) {
    // A talk's tags are about its idea; her glam niche tags don't fit it.
    const tags = w.talk ? [...w.tags.slice(0, PER_POST - 1), ALWAYS] : choose(stats[platform] || {}, { scene: w.tags, trend, core });
    const text = platform === "tiktok" ? w.tiktok : w.caption;
    out[platform] = { tags, text: `${text}\n\n${tags.map((t) => "#" + t).join(" ")}` };
  }
  return out;
}

// ------------------------------------------------------------------ learning
const WEIGHTS = { likes: 1, reactions: 1, comments: 3, shares: 4, reposts: 4, saves: 4, follows: 8 };

/** One number for how a post did: its reach plus weighted engagement. */
export function postValue(metrics) {
  const m = Object.fromEntries((metrics || []).map((x) => [x.type || x.name, x.value]));
  const reach = m.views || m.reach || m.impressions || 0;
  let eng = 0;
  for (const [k, w] of Object.entries(WEIGHTS)) eng += (m[k] || 0) * w;
  return reach + 10 * eng;
}

/**
 * Score the tags of a post that has had 48h: log of its value against her median
 * post on that platform, added to each tag it carried.
 */
/**
 * The same lift, scored by format (photo / reel) and Prague posting hour, so the
 * posting slots and the photo/Reel mix can follow what works for her
 * (state.context[platform]["kind:photo" | "hour:12"] = {n, sum}).
 */
function learnContext(state, platform, context, lift) {
  if (!context) return;
  state.context = state.context || {};
  const c = (state.context[platform] = state.context[platform] || {});
  for (const key of [context.kind && `kind:${context.kind}`, context.hour != null && `hour:${context.hour}`].filter(Boolean)) {
    const s = (c[key] = c[key] || { n: 0, sum: 0 });
    s.n += 1;
    s.sum += lift;
  }
}

export function learn(state, platform, tags, value, context) {
  state.hashtags = state.hashtags || {};
  state.values = state.values || {};
  const hist = (state.values[platform] = [...(state.values[platform] || []), value].slice(-30));
  const sorted = [...hist].sort((a, b) => a - b);
  const median = sorted[Math.floor(sorted.length / 2)] || 1;
  const lift = Math.log((value + 1) / (median + 1));
  learnContext(state, platform, context, lift);
  const stats = (state.hashtags[platform] = state.hashtags[platform] || {});
  for (const t of tags) {
    if (t === ALWAYS) continue;
    const s = (stats[t] = stats[t] || { n: 0, sum: 0 });
    s.n += 1;
    s.sum += lift;
  }
  // Keep the 300 most-used.
  const keys = Object.keys(stats);
  if (keys.length > 300) {
    for (const k of keys.sort((a, b) => stats[a].n - stats[b].n).slice(0, keys.length - 300)) delete stats[k];
  }
}
