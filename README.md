# ballsdex-aichat

A chat companion for [Ballsdex](https://github.com/Ballsdex-Team/BallsDex-DiscordBot) v3, powered by
Google's Gemini API, a model on your own machine, or both. Mention the bot or DM it to talk, or use `/chat`. It's not a dumb chatbot — it can
look up the player's own collection (and, if you allow it, collectible stats, search, and artwork)
through function calling, so it answers from your bot's real data instead of making things up.

## Features

- **Talk naturally** — mention the bot, DM it, or run `/chat`. `/forget` clears a channel's memory.
  The AI knows who it's answering in a busy channel, and its replies **never ping anyone**: a
  mention in a reply shows as a name but notifies no one, and `@everyone`/`@here` do nothing.
- **Knows your bot** — the bot's name and collectible name (and your `/about` description, if you've
  customized it) are baked into every request, so the AI stays in character as *your* bot.
- **Knows how your bot works** — your bot's own slash commands, with Discord's descriptions, are a
  lookup it can always use (staff commands are left out), and the `facts` box holds whatever else it
  should know: how your currency is earned, server rules, this week's event. Without them a model
  guesses, and gets it wrong.
- **Reads live game data** — the speaker's own collection is always available (it can never read
  anyone else's), at two levels of detail the AI picks between:
  - *Overview* — one entry per kind of collectible, with how many copies, rarity, attack/health and
    when it was last caught, plus overall totals and completion percentage.
  - *Individual copies* — one entry per specific collectible, with its own ID, its personal
    attack/health including that copy's bonus roll, its catch date, and its special, favorite and
    untradeable flags when set.

  Either can be ranked by whatever the question calls for (rarest, most owned, strongest, best
  roll, most recent…) and filtered by name, specials-only or favorites-only — so "what's my
  rarest?", "what do I have most of?" and "what's my best-rolled one?" are all answered from real
  data. Collectible stats/search and artwork are separate, **off-by-default** tools so rare or
  unreleased collectibles can't be leaked; even when enabled, only released collectibles show.
- **Knows your events** — optionally (off by default), it can list your special events, each marked
  active or not, so "what's on right now?" and "did I miss that one?" both get real answers. Hidden
  events are never included.
- **Currency-aware** — if you've configured a currency, it can tell the speaker their balance in
  your currency's own name. If you haven't (most instances), the tool isn't offered at all — no
  setup, no stray mentions of a currency your game doesn't have.
- **Lookup planning (optional, off by default)** — Google's Gemini Decision 1, which has its own free
  quota, can pick the lookup a message needs before the chat model runs, so a balance or collection
  question takes one chat request instead of two. See [Lookup planning](#lookup-planning-off-by-default).
- **Local models (optional, off by default)** — a model on your own machine, through Ollama,
  LM Studio, llama.cpp or vLLM, can answer whatever Google can't (a spent quota, an error, a long
  line), or answer first and leave Google the overflow, or answer everything with no Google key at
  all. Hosted gateways such as OpenRouter work too. See [Local models](#local-models-off-by-default).
- **Optional web search** — off by default; when on, uses Gemini's built-in Google Search grounding to
  answer with current information.
- **Two built-in profiles** — *Gemini* (Flash-Lite: the best replies, about 950 requests a day) and
  *Gemma* (Gemma 4: about 27,000 requests a day, slower, for busy bots). Each profile is two models
  sharing the work: every turn goes to whichever has room first, and every cap is set just under
  Google's free tier. *Custom* keeps your own models and rate. See [Profiles](#profiles).
- **Always-on model fallback** — if a model hits its quota, errors, or can't be reached, the next one
  is used automatically, so the bot keeps working. (A rejected API key stops right there instead —
  every model would reject it the same way.) A model that has spent its daily quota is remembered
  and skipped to the back of the queue until it resets, rather than being retried into a rejection
  every turn.
- **Built for shared keys** — every Gemini call goes through a rate-limited queue, so one API key used
  across multiple servers never bursts past its quota. Requests wait their turn instead of dropping.
- **Quota protection** — request and token pacing per model, a waiting-list door that turns new
  messages away when the line is too long, one per-user cooldown shared by `/chat` and mentions, a
  daily stop per model, and an optional daily request budget that makes the bot bow out gracefully
  rather than start failing. See [Quota protection](#quota-protection).
- **Says what it did** — every turn writes one log line: the model that answered, the ones that
  failed before it and why, the lookups, tokens and time. Stored replies keep the model that wrote
  them. See [The log](#the-log).
- **Free to run** — designed around Google AI Studio's permanent free tier (no credit card).

## Installation

Add this to your instance's `config/extra.toml`:

```toml
[[ballsdex.packages]]
location = "git+https://github.com/OLi51/ballsdex-aichat.git@1.9.0"
path = "aichat"
enabled = true
```

Then `docker compose build` and run migrations as usual (they run automatically on `docker compose up`).

### Updating

**The latest tag is always the stable one** — every tag is a release that ran on a live instance
before being cut. There is no unstable or pre-release channel; `main` between tags may be
mid-refactor, so pin a tag rather than a branch.

There is no auto-update: packages are installed when the Docker image is built, and the bot never
fetches anything at runtime. To move to a new version, **change the `@<version>` in the snippet
above**, then:

```
docker compose build
docker compose down && docker compose up -d
```

If you forget to bump the version in `extra.toml`, nothing changes — the pinned tag is what gets
installed. Check the [releases page](https://github.com/OLi51/ballsdex-aichat/releases) for what's
new; anything that needs a settings change or a migration is called out in the release notes.

**1.9.0** came out of the first test on a live bot. Its migration adds `facts` (empty) and a `model`
column on stored replies, so nothing changes until you fill `facts` in. Each turn now writes a log
line saying which model answered (see [The log](#the-log)); a model that keeps failing on Google's
side is set aside for longer each time; a local Gemma 4 is asked not to reason, and a local model on
your own machine is loaded when the bot starts. The AI can look up your bot's slash commands, and is
told to join in with off-topic chat and not to make up how your game works.

**1.8.0 adds local models** (see [Local models](#local-models-off-by-default)). Its migration adds
the *Local model* settings with `local_mode` **off**, so nothing changes until you turn it on. It
also brings two changes from trying 1.7.0 against Google: lookup planning's questions are reworded
so collection and copies lookups run ahead, where in 1.7.0 none did, and Gemma requests get 45
seconds instead of 30, after a real answer took 33.

**1.7.0 adds lookup planning** (see [Lookup planning](#lookup-planning-off-by-default)). Its
migration adds one setting, `decide_lookups`, which is **off**, so nothing changes until you turn it
on. It also needs google-genai 3.2.0 or later (the Docker build installs it).

**1.6.1** needs no settings change or migration. It makes the Gemma profile quicker and steadier:
Gemma 4 is asked to think as little as it can before answering, each request gets 30 seconds
instead of 90, and a model that errors on Google's side or doesn't answer in time is tried after
the other one for a minute.

**1.6.0 adds profiles** (see [Profiles](#profiles)). Its migration puts a settings row that was
still on 1.5.1's defaults (the two Flash-Lite models at 12 a minute) on the built-in **Gemini**
profile, which uses the same models and adds the new caps. A row you had changed goes on **Custom**,
which keeps your models and rate exactly as they were. Either way the new waiting-list door is on at
60 seconds; set `max_wait_seconds` to 0 to queue without limit, as 1.5.1 did.

**1.5.1 renamed the Python distribution** from `ballsdex-aichat` to `aichat`, so it matches
`path = "aichat"` (the package index builds its install snippet from that name). The repository,
the import path and the snippet above are unchanged, and Docker builds need nothing. If you
installed the package some other way, run `pip uninstall ballsdex-aichat` before installing 1.5.1,
so two distributions don't both claim the same files.

## Setup

1. Get a free Google AI Studio API key at <https://aistudio.google.com/apikey> — no credit card
   required, just a Google account.
2. In the admin panel, open **AI chat settings**, paste the key into `api_key`, and tick `enabled`.
   (Or skip the key and run a model of your own: see [Local models](#local-models-off-by-default).)
3. Optionally edit `personality` to give the bot a voice. You do **not** need to tell it its own name
   or what's collected — that's injected automatically from your core settings. Just describe the
   personality.
4. Optionally fill in `facts` with what the bot should know about your game and server: how the
   currency is earned, what the main commands are for, rules, current events. It's sent with every
   message, so keep it to a short paragraph or list (2,000 characters at most).
5. Optionally restrict it to specific **server** channels with `allowed_channel_ids` (DMs are never
   restricted by that list — see below).

### Direct messages

`/chat` and `/forget` work in DMs out of the box (they arrive as interactions, which don't need any
extra intent).

Free-text DM chat — just messaging the bot without a command, like old Shapes bots — additionally
requires the bot to receive DM message events, which **stock Ballsdex does not enable**. To turn it on,
add `dm_messages=True` to the `discord.Intents(...)` call in `ballsdex/core/bot.py`, then rebuild. Note
that's a core edit outside this package, and a `git pull` of Ballsdex may revert it.

### Profiles

Pick one in the admin panel's `profile` field. Google's free tier meters every model separately, per
minute and per day, so each built-in profile is **two models that share the work**: a turn goes to
the first model in the list unless it's busy and the other has room sooner, and a whole turn stays
on one model. The first model is the better one; the second is there for overflow, and for when the
first has run out for the day.

- **Gemini** (default): `gemini-3.5-flash-lite`, then `gemini-3.1-flash-lite`. The best replies.
  The limit that matters is requests per day: 500 per model on the free tier, about **950 a day**
  between the two after aichat's safety margin. A reply that looks something up costs 2 requests,
  so think of it as a few hundred conversations a day.
- **Gemma**: `gemma-4-26b-a4b-it`, then `gemma-4-31b-it`. For busy bots: 14,400 requests per model
  per day, about **27,000 a day** between the two. Slower, and the free tier allows only 16K input
  tokens a minute per model, and every lookup re-sends the whole conversation. So this profile sends
  less: a shorter memory, shorter lists, at most 3 requests per reply, and it waits for the token
  allowance to refill rather than failing. Gemma 4 thinks before every answer unless told not to, so
  aichat asks it for the least thinking it allows. Measured on Gemma 4's own tokenizer, a plain chat
  reply costs 1,600 to 2,500 input tokens and the heaviest (two big lookups, then the answer) 9,000
  to 12,000, so each Gemma model manages at least one reply a minute at worst and five to eight
  plain ones.
- **Custom**: your own `model`, `fallback_models` and `requests_per_minute` (in the *Custom
  profile* section), with no token pacing, daily stop or history budget: how 1.5.1 worked. For a
  paid key, or models the built-in profiles don't cover.

Every cap, per profile. Google's own free-tier limits are in brackets.

| | Gemini | Gemma | Custom |
|---|---|---|---|
| Models | 3.5 Flash-Lite, 3.1 Flash-Lite | Gemma 4 26B A4B, Gemma 4 31B | yours |
| Requests a minute, per model | 12 (15) | 27 (30) | `requests_per_minute` |
| Input tokens a minute, per model | 200K (250K) | 14K (16K) | not paced |
| Largest single request | 200K | 12K | no cap |
| Requests a day, per model | stops at 475 (500) | stops at 13,680 (14,400) | `daily_request_budget` only |
| Conversation memory sent | `max_history`, at most ~8K tokens | `max_history`, at most ~1.5K tokens | `max_history` |
| Requests per reply | up to 5 | up to 3 | up to 5 |
| List lengths (default / most) | 25 / 100 | 10 / 30 | 25 / 100 |
| Time allowed per request / per reply | 60 s / 180 s | 45 s / 300 s | 60 s / 180 s |
| Web search | no (see below) | no | Gemini 2.x and 1.5 only |

The waiting-list door (`max_wait_seconds`), the queue of 30, the per-person cooldown and
`daily_request_budget` apply to every profile; see [Quota protection](#quota-protection).

**With Custom**, `model` is the primary and `fallback_models` a semicolon-separated list of backups,
tried in order on any failure. Copy exact model IDs from Google AI Studio; limits and model IDs
vary by account and change over time, and Google retires IDs (`gemini-2.5-flash-lite`, for
instance, is already gone for new projects), so a stale fallback just adds a dead entry.

**Web search caveat:** Gemini's Google Search grounding is free only on **Gemini 2.x** models
(~1,500/day) — *not* on Gemini 3.x. Confirmed empirically against both `gemini-3.1-flash-lite` and
`gemini-3.5-flash-lite`: plain chat calls succeed, but a grounded call immediately 429s on zero
search-grounding quota. So with either built-in profile, `allow_web_search` gracefully falls back
to answering without search. Free web search realistically isn't available alongside the
high-throughput free models; a Custom profile with a Gemini 2.x model is the way to get it.

### Data exposure (off by default)

These tools are disabled until you turn them on, so a curious user can't coax the AI into leaking things:

- **`allow_stats_lookup`** — look up and search released collectibles' stats (rarity, health, attack,
  capacity).
- **`allow_artwork`** — fetch and post a released collectible's artwork in chat.
- **`allow_special_events`** — list your special events (see below).
- **`allow_web_search`** — let the AI search the web via Gemini's Google Search grounding.

The player's own data — collection, individual copies, and balance — is always available and is
unaffected by these; it is bound to the speaker's Discord ID, so the AI can never be talked into
reading someone else's. Even with the tools on, only released (enabled) collectibles are ever
exposed — never rare, unreleased, or admin-only ones.

#### Special events

With `allow_special_events` on, the AI can list your events — name, emoji, catch phrase, whether
those cards are tradeable, start/end dates, and an `active` flag. `active` uses the *same* window
core uses to decide what can actually spawn, so it matches what players can really catch; an event
with no dates counts as permanently active.

**Events that aren't hidden are all returned**, finished and not-yet-started included, each flagged
accordingly — that's deliberate, so the bot can say "that ended last Tuesday" instead of pretending
an event never existed. It's also why the toggle defaults to off: a non-hidden event you've created
but not announced yet would show up. If you stage events in advance, either keep them `hidden` until
launch (they are *never* listed, toggle or not) or leave this off.

### Lookup planning (off by default)

With **`decide_lookups`** on, each turn first asks Google's **Gemini Decision 1** which lookup the
message needs. Decision answers multiple-choice and yes/no questions with a confidence for each, and
has its own free quota (200 requests and 50K input tokens a minute, 10,000 requests a day), separate
from the chat models'. aichat acts on an answer only when Decision is at least 85% sure of it:

- **Nothing to look up** (greetings, small talk, opinions): the chat model gets no lookup tools that
  turn, which makes the request smaller and keeps the model from wandering into one.
- **The speaker's balance, the events list or the bot's commands**: aichat runs the lookup first and adds the result to
  the message, so the reply takes one chat request instead of two.
- **The speaker's collection or copies**, when no collectible is named and the order, specials-only,
  favourites-only and full-list questions are all settled: the same, with those settings.
- **Anything else, or anything Decision isn't sure of**: function calling, exactly as with planning
  off.

The tools still go along with a looked-up result, so the model can call another one if the result
doesn't answer the message. Under Gemma, a long result is cut to fit the request cap.

Decision reads the newest ~1,200 tokens of the conversation, and a request costs about 1,050 input
tokens, so its per-minute token quota covers about 47 turns a minute. Its requests show in Daily usage as
`gemini-decision-1` and **don't count against `daily_request_budget`**; aichat paces them to the
free tier and stops asking at 9,500 a day. When Decision can't help, the turn goes ahead with
function calling and nothing is lost but the saving:

- it takes more than 5 seconds, or fails on Google's side: it's left alone for a minute;
- its per-minute quota is full: it's skipped until there's room again, and the turn doesn't wait for
  it more than a second;
- its daily quota is spent: it's skipped until the quota resets;
- it refuses the request (for instance a key that can't use Decision): planning is off until the bot
  restarts, and the log says why.

Every turn's log line (see [The log](#the-log)) ends with its plan, `plan: …`: Decision's choice, its
confidence and how long it took.

**Tried against Google** with the live check's 14 sample messages: Decision picked the right lookup
for all of them, in 0.24 to 1.5 seconds each. aichat acted on 8: no tools for small talk, and a
lookup run first for the balance, the events, and collection or copies questions such as "what's my
rarest?", "show me my whole collection" and "what's my strongest special copy?". The other 6 went
to function calling: two name a collectible, and on four Decision wasn't sure enough. To see it on
your own key, run `scripts/live_check.py decide` (see [Development](#development)).

### Local models (off by default)

A model on your own machine can share the work with Google, or do all of it. aichat talks to it
through the OpenAI-compatible endpoint that [Ollama](https://ollama.com), LM Studio, llama.cpp's
server and vLLM all offer, with the same lookups, history and caps as Gemini. Its replies cost no
Google quota, and its requests show in Daily usage as `local:<model>` without counting against
`daily_request_budget`.

Set it up under **Local model** in the admin panel:

- `local_mode`:
  - **Fallback**: Google answers as usual, and the local model answers whatever Google can't: the
    daily stop or `daily_request_budget` reached, a refused key, an error, or a waiting list too
    long to join (instead of turning the message away).
  - **First**: the local model answers whenever it has a free slot. Google takes the messages that
    arrive while it's busy, and any it fails.
  - With **no `api_key`**, the local model answers everything, whichever mode is chosen.
- `local_base_url`: the server's OpenAI-compatible address, ending in `/v1` (see below for Docker).
- `local_model`: the model's name on that server, as `ollama list` shows it (for example
  `gemma4:e4b`).
- `local_context_tokens` (8,192): the context the server runs the model with. Each request is kept a
  quarter under it, leaving the rest for the reply, and history gets a quarter of what's left. From
  16,384 up, a turn gets Gemini's five rounds and longer lookups; under it, Gemma's three.
- `local_max_concurrent` (1): replies worked on at once. One suits a single graphics card. Up to
  twice that many wait for a slot; past that, a message is turned away like at the waiting-list door.
- `local_timeout_seconds` (120): per request. The first request after a while also loads the model.

**Gemma 4 is asked not to reason**, as on Google: a local Gemma 4 thinks before every answer unless
told not to, which on `gemma4:e4b` meant about 900 output tokens a reply that nobody saw, and a
slower answer.
aichat sends `reasoning_effort: none` for it; a server that refuses that is asked again without it,
and isn't sent it again. Other models keep their own default.

**Loaded when the bot starts.** With a local model on this machine or its network (`localhost`,
`host.docker.internal`, a private address or a Compose service name), aichat sends it a one-token
request when the bot starts, so the server loads the model before anyone is waiting, and logs how
long that took. Hosted gateways are left alone. Ollama unloads a model after five minutes unused,
and loading `gemma4:e4b` took 38 seconds on the first test machine, so the next message pays that
again. To keep it loaded, set `OLLAMA_KEEP_ALIVE` on the Ollama server, the same way as
`OLLAMA_CONTEXT_LENGTH` below: `30m` for half an hour, or `-1` for as long as Ollama runs. The model
holds its graphics memory for that long.

Local turns run beside Google's queue, not in it, so a slow local reply never holds up a Google one.
Lookup planning and web search are Google features and are left out of local turns.

#### Which model, on what hardware

[Gemma 4](https://ollama.com/library/gemma4) is a good start: it supports tool calling, and it's
the family the Gemma profile already uses. Sizes are approximate; `ollama ps` shows whether a loaded
model fits on the GPU (`100% GPU`) or spills onto the CPU, which is much slower.

| Hardware | Model | Mode |
|---|---|---|
| No graphics card | Google only. A CPU can run `gemma4:e2b`, but a reply takes tens of seconds. | Off, or Fallback at most |
| 8–16 GB graphics card | `gemma4:e4b` (about 10 GB) | Fallback |
| 24 GB or more | `gemma4:26b` (about 18 GB, quick: 4B parameters active per token) or `gemma4:31b` (about 20 GB, slower) | First |

#### Context size: set it on the server

**Ollama runs a model with only 4K tokens of context on a graphics card under 24 GB**, unless told
otherwise, and quietly cuts a longer request down to fit: the reply then forgets the start of the
conversation. aichat sends up to 6K at its default of 8,192. So
either start Ollama with a bigger context, or lower `local_context_tokens` to match:

- Linux: `OLLAMA_CONTEXT_LENGTH=8192 ollama serve`, or `Environment="OLLAMA_CONTEXT_LENGTH=8192"` in
  its systemd service.
- Windows and macOS: set `OLLAMA_CONTEXT_LENGTH` to `8192` as a user environment variable, then quit
  Ollama from the tray or menu bar and start it again.

`ollama ps` shows the context a loaded model runs with. aichat logs a warning when the server
counts far fewer tokens than it was sent, but only a clear cut shows that way; `scripts/live_check.py
local` (see [Development](#development)) tells for sure.

#### Reaching the server from Docker

Ballsdex runs in Docker, so `localhost` inside the bot's container is the container itself, not
your machine:

- **Ollama on the same machine**, Docker Desktop (Windows, macOS): use
  `http://host.docker.internal:11434/v1`.
- **Same machine, Linux**: the same address, after adding this to the bot's service in
  `docker-compose.yml`, and starting Ollama with `OLLAMA_HOST=0.0.0.0` so it listens beyond
  localhost:

  ```yaml
      extra_hosts:
        - "host.docker.internal:host-gateway"
  ```

  Ollama has no password, so don't let port 11434 through your firewall from the internet.
- **Ollama as another Compose service** named `ollama`: `http://ollama:11434/v1`.
- **Another machine on your network**: `http://<its address>:11434/v1`, with `OLLAMA_HOST=0.0.0.0` on
  that machine.

LM Studio's server is on port 1234 (`http://host.docker.internal:1234/v1`), llama.cpp's on 8080
and vLLM's on 8000. An address with no path gets `/v1` added.

#### Hosted gateways

[OpenRouter](https://openrouter.ai) (`https://openrouter.ai/api/v1`) and
[ZenMux](https://zenmux.ai) (`https://zenmux.ai/api/v1`) speak the same protocol: put the
gateway's key in `local_api_key` and its model ID in `local_model`. Unlike your own server, they
have limits, so set them:

- `local_requests_per_minute`: OpenRouter's free models allow 20.
- `local_daily_limit`: OpenRouter's free models allow 50 a day, or 1,000 once you've bought $10 of
  credits; for a paid model, whatever keeps you inside your spending limit. aichat's day ends at
  midnight US Pacific, like Google's; OpenRouter's at midnight UTC.

When a limit is reached, or the gateway refuses, Google answers instead (if there's a key).

### Quota protection

The profile sets the per-model pacing and the daily stop (see [Profiles](#profiles)); the
settings in the **Quota protection** section of the admin panel add to them. What the bot has
actually spent, in requests and in input and output tokens, is visible under **Daily usage**.

**Request pacing** spaces out the actual API calls across every server this bot is in: 12 a minute
per model on Gemini, 27 on Gemma, `requests_per_minute` (default 12) on Custom. On Custom, keep it
just under your model's real per-minute quota, and raise it on a paid plan.

**It counts API requests, not replies.** A reply costs one request, plus one more for every round of
tool use — so a reply that looks something up in your data typically costs 2, and a question that
chains several lookups can cost 4 or 5. At the default of 12 that's roughly 6 lookup-style replies a
minute. Budget for the requests, not the conversations.

It is also **per model**. The free tier meters each model ID separately, so a primary plus one
fallback is two independent 15/min buckets rather than one. The bot prefers your primary and only
spills over to a fallback when the primary's bucket is actually busy — so a quiet instance always
gets your best model, and a busy one gets an answer instead of a wait. A model that answers with a
per-minute 429 anyway (something else is using the same key, say) is left alone for as long as the
error asks, up to a minute, so the next turn goes to the other model. A model that fails on
Google's side (a 5xx error, or no answer before the per-request time runs out) is tried after the
other one for a minute. Nothing waits for it: if it's the only one left, it's still tried.

**Token pacing** (Gemini and Gemma) counts the input tokens sent to each model in the last minute,
and holds a request until it fits under the profile's pace. Each request is sized before it is sent,
from an estimate that counts digits one by one (Gemma's tokenizer gives every digit its own token),
and the count Google reports afterwards corrects the estimate as the bot runs. A lookup whose result
would push the next request past the profile's largest-request cap is cut short to fit, keeping its
first rows (the list is already sorted by what was asked) and telling the AI how many were left out.
On Gemma, which re-sends the whole conversation on each lookup, this is what keeps a "list all my
cards" from turning into a request the free tier can never accept.

**The waiting-list door: `max_wait_seconds`** (default 60). Replies are made one at a time, so a busy
moment builds a line, and on a free key the line moves at the pace of the quota. Without a limit,
the twentieth person waits minutes for "what's my best attack card?". The bot estimates how long a
new message would wait (turns ahead of it, times how long a turn is taking: measured, or what the
request and token pacing allow, whichever is slower) and, past this many seconds, turns it away:
a ⏳ on a mention, a quiet note on `/chat`. That doesn't use up the person's cooldown, so they can
try again as soon as the line is shorter. 0 turns the door off; the queue of 30 still applies.

**The daily stop** (Gemini and Gemma) stops sending to a model once it has made the profile's
number of requests today: 475 on Gemini and 13,680 on Gemma, 95% of Google's daily limit, leaving
room for anything else on the key. The other model carries on; when both have stopped, the bot
answers with its "back tomorrow" line until Pacific midnight.

**Daily exhaustion is handled separately**, because it's a different problem: a model that has spent
its ~500-a-day allowance will keep saying so until the quota resets, and no amount of pacing helps.
When a model reports its *daily* quota gone, the bot remembers and sorts it last for the rest of the
day, so the chain stops opening every turn with a request that can only be rejected. Per-minute
429s are deliberately not treated this way — those mean "wait a moment", not "come back tomorrow",
and benching a good model over one busy minute would be far worse than the wasted retry.

This is remembered in the database, so it survives a restart, and it expires by itself at Pacific
midnight — a new day is simply a new row. An exhausted model is *demoted, never dropped*: that
belief comes from a single API response, so it still gets tried as a last resort rather than risking
an empty chain and a silent bot. If a flagged model answers after all, the flag is cleared on the
spot. You can see which models are flagged under **Daily usage**.

Once **every** model in the chain is flagged, the bot answers with the "back tomorrow" line without
making any request — trying models that have each just said "not until tomorrow" would only add
rejected requests. One turn every 30 minutes still runs the chain as a probe, so the bot comes back
by itself if a flag was wrong or you raised your quota mid-day (by enabling billing, say).

**`user_cooldown_seconds`** (default 10) is the minimum gap between one person's messages, across
**both** `/chat` and mentions/DMs — one shared budget per person. Previously `/chat` had a hardcoded
5-second cooldown and the mention path had none at all, so mentioning the bot was the cheapest way
for one person to drain a shared key; splitting the limit per path just relocates that problem.
Mentions sent too soon get a ⏳ reaction, `/chat` gets a quiet ephemeral note — neither costs an API
request. Set to 0 to disable.

Separately from the cooldown, **each person can have only one message waiting at a time**: while
their last message is still queued or being answered, another one gets the same ⏳ or note. The
cooldown spaces out *arrivals*, but when replies are slow (a busy queue, a multi-lookup question),
one fast talker could otherwise still line up several turns ahead of everybody else.

A message the bot ignores — in a channel outside `allowed_channel_ids` — gets no reaction and does
not use up the person's cooldown.

This one is about **fairness, not quota**. The rate limiter already stops the bot bursting past your
per-minute quota, and the daily budget covers the day; what the cooldown prevents is one fast talker
filling the queue so everyone else waits behind them. That's why 10s is a reasonable default and
going much higher buys little — see the note below.

**`daily_request_budget`** (default 0 = no budget) stops the bot after a set number of API requests
in a day, replying with a friendly "back tomorrow" line rather than failing. The count is stored in
the database, so it survives a restart, and it resets at midnight US Pacific — the same moment
Google's free daily quotas do. Set it if you'd rather the bot go quiet on its own terms than have
every request start failing mid-conversation when the real quota runs out. The free tier gives
roughly 500 requests/day *per Flash-Lite model*, so a primary and a fallback is ~1,000; the built-in
profiles already stop each model a little short of its own limit.

The budget is checked when a turn actually starts, not when the message arrives, so messages that
were waiting in the queue when the budget ran out get the "back tomorrow" line instead of all
running anyway. The one turn already running is allowed to finish, so the budget can overshoot by
that turn's few requests rather than abandoning a reply it has already paid for.

The budget is **global to the bot, not per Discord server**. It protects your API key, and the key
is what all your servers share — so a busy server can spend the day's budget and a quiet one will
find the bot resting. It's also global to the *host*: the day boundary is US Pacific regardless of
where your server is or what timezone it's set to, because that's when Google's quota actually
resets. A budget counting your local midnight would either free up while the real quota was still
exhausted, or stay locked for hours after it had already refilled.

## The log

Every turn writes one line to the bot's log, under `ballsdex.packages.aichat`:

```
Turn for alice (gemma) done in 35.2 s: answered by gemma-4-31b-it (after gemma-4-26b-a4b-it 503); 2 requests, lookups none, 1,412 in / 96 out tokens, plan: nothing to look up (chat at 0.94), in 0.31 s
Turn for bob (local) done in 9.1 s: answered by local:gemma4:e4b; 2 requests, lookups get_my_balance, 2,950 in / 41 out tokens, plan: not asked (local)
```

- In brackets: the profile the turn ran under (`gemini`, `gemma`, `custom`), or `local`.
- `answered by`: the model whose reply was sent, `+search` when it searched the web. The models
  that failed before it follow, each with why: the HTTP status (`503`, `429`, `429 daily`, `400`),
  `timeout`, `too large` (over the request cap) or the network error.
- `requests` counts every request, the failed ones too; the tokens are Google's or the server's
  own count where it gave one. `(1 came back empty)`: a reply with neither text nor a lookup,
  which is asked again once.
- `lookups`: the tools the answering model called, in order; `(planned)` marks one lookup planning
  ran first.
- `gave up` instead of `done`: every round was used up, or the reply came back empty twice, and
  the user got the "tangled up" apology.
- When no model answers, the line is a warning, `failed` or `was cancelled (job timeout?)`, ending
  in `not answered (…)` with every failure. Then comes the usual reply about why, and with a local
  model, the line for its own try.

A model that fails on the server's side (a 5xx, or no answer in time) is tried after the others
for a minute, then 2, 5 and 15 minutes if it keeps failing, and back to a minute once it answers.
The warning for each failure says for how long.

In the admin panel, **AI chat messages** shows each stored reply's model, and can be filtered by it.

## Development

The tests run the real package against stand-ins for Ballsdex core (`tests/stubs/`), a throwaway
SQLite database, a fake Gemini and a stand-in OpenAI-compatible server, so no bot, key or network
is needed:

```
uv run --group dev pytest
```

Two scripts check the caps against reality:

- `scripts/measure_tokens.py` runs the real client under each built-in profile against a dummy
  world, and prints the input tokens of every request it would send, by aichat's estimate and, given
  Gemma 4's tokenizer files, by the real count.
- `scripts/live_check.py` sends a few requests per built-in model with your own key
  (`GEMINI_API_KEY=...`), and reports Google's token counts next to the estimate, whether the model
  sends thinking text back, and whether it calls the tools properly. It then asks Gemini Decision 1
  to plan fourteen sample messages and prints each answer, its confidence and the plan aichat would
  make; `scripts/live_check.py decide` runs only that part.
- `scripts/live_check.py local <address> <model> [context]` checks a local model or gateway
  instead (`LOCAL_API_KEY=...` if it needs one; no Google key): the same chat and tool requests,
  through the client aichat uses, then the same text at half and at full size for the context, to
  see whether the server takes the full one whole. For Ollama on your own machine:
  `uv run --group dev python scripts/live_check.py local http://localhost:11434/v1 gemma4:e4b`

### Releasing

A version bump that reaches `main` is the release. On every push to `main`,
`.github/workflows/release.yml` runs the tests and, if they pass and no tag has `pyproject.toml`'s
version yet, tags that commit with it (`1.6.1`, no `v`). If `release-notes/<version>.md` exists, it
also publishes the GitHub release from that file, with its first line (`# <title>`) as the title.
A version that is already tagged is left alone, so later pushes to `main` release nothing.

So to release: bump `version`, write `release-notes/<version>.md`, and merge to `main`. The tag
follows within a few minutes, and the package index lists it at its next run. Forgot the notes?
Add the file, then run the workflow again from the Actions tab.

## License

MIT, see `LICENSE`.
