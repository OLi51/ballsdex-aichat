# ballsdex-aichat

A chat companion for [Ballsdex](https://github.com/Ballsdex-Team/BallsDex-DiscordBot) v3, powered by
Google's Gemini API, a model on your own machine, or both. Mention the bot, reply to it, DM it, or
use `/chat`. It's not a dumb chatbot — it can look up the player's own collection (and, if you allow
it, collectible stats, search, and artwork) through function calling, so it answers from your bot's
real data instead of making things up. With an image, music or speech server on your machine it can
also make pictures, songs and speech when someone asks.

## Features

- **Four ways in** — mention the bot, reply to one of its messages (no ping needed), DM it, or run
  `/chat`. `/forget` clears a channel's memory. The AI knows who it's answering in a busy channel,
  and its replies **never ping anyone**: a mention in a reply shows as a name but notifies no one,
  and `@everyone`/`@here` do nothing.
- **Knows your bot** — the bot's name and collectible name (and your `/about` description, if you've
  customized it) are baked into every request, so the AI stays in character as *your* bot.
- **Knows how your bot works** — your bot's own slash commands, with Discord's descriptions, are a
  lookup it can use (staff commands are left out), and **facts** hold whatever else it should know:
  how your currency is earned, server rules, this week's event. Each fact is sent with every
  message, or kept as a lookup the AI opens when a question needs it. Without them a model guesses,
  and gets it wrong.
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
  data. Collectible stats/search and artwork are separate, **off-by-default** lookups so rare or
  unreleased collectibles can't be leaked; even when enabled, only released collectibles show.
  Every lookup only reads: the AI can never give, trade or change anything.
- **Knows your events** — optionally (off by default), it can list your special events, each marked
  active or not, so "what's on right now?" and "did I miss that one?" both get real answers. Hidden
  events are never included.
- **Currency-aware** — if you've configured a currency, it can tell the speaker their balance in
  your currency's own name. If you haven't (most instances), the lookup isn't offered at all.
- **Any model, in any order** — chat, pictures, songs and speech each have a **route**: an ordered
  list of steps, each a provider and a model with its own limits. Providers are Google AI Studio,
  any OpenAI-compatible server or gateway (Ollama, LM Studio, llama.cpp, vLLM, OpenRouter), ComfyUI,
  or an HTTP endpoint of your own. Presets fill a route in one click: *Gemini* or *Gemma* on
  Google's free tier, *Local only*, or *Cloud first* (Google, then your own model). See
  [Routing](#routing).
- **Pictures, songs and speech (optional, off by default)** — asked for in chat, through any of the
  four ways in; the file follows the reply. *Find* sees a ComfyUI, Kokoro or LocalAI server already
  running on your machine and sets it up in one click. See
  [Pictures, songs and speech](#pictures-songs-and-speech-off-by-default).
- **Lookup planning (optional, off by default)** — Google's Gemini Decision 1, which has its own free
  quota, can pick the lookup a message needs before the chat model runs, so a balance or collection
  question takes one chat request instead of two. See [Lookup planning](#lookup-planning-off-by-default).
- **Optional web search** — off by default; when on, uses Gemini's built-in Google Search grounding to
  answer with current information.
- **Always-on fallback** — if a step hits its quota, errors, or can't be reached, the next one
  answers, so the bot keeps working. A step that keeps failing is set aside for longer each time,
  and one that has spent its daily quota is tried last until the quota resets.
- **Built for shared keys** — every Google call goes through a rate-limited queue, so one API key used
  across multiple servers never bursts past its quota. Requests wait their turn instead of dropping.
- **Quota protection** — request and token pacing per model, a waiting-list door that turns new
  messages away when the line is too long, one per-user cooldown for every way in, a daily stop per
  model, and an optional daily request limit that makes the bot bow out gracefully rather than
  start failing. See [Quota protection](#quota-protection).
- **One settings page** — *Setup* until something works, then an *Overview* of what the bot is
  doing (each route's state, each provider's last answer and error, which ways in work, today's
  usage, the last 50 turns) and a tab for each part. Every built-in number and text is in
  *Advanced*, to fiddle with. See [The settings page](#the-settings-page).
- **Says what it did** — every turn writes one log line and one record: the model that answered,
  the ones that failed before it and why, the lookups, tokens and time. See [The log](#the-log).
- **Free to run** — designed around Google AI Studio's permanent free tier (no credit card), or
  your own hardware.

## Installation

Add this to your instance's `config/extra.toml`:

```toml
[[ballsdex.packages]]
location = "git+https://github.com/OLi51/ballsdex-aichat.git@2.1.0"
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

**2.0.0 replaces the settings with one page** (see [The settings page](#the-settings-page)). Its
migrations move a 1.x setup onto providers, routes and steps, so the bot answers as it did:

- the API key becomes a provider named `google`, and the profile the Chat route's preset (Gemini or
  Gemma; Custom keeps your models and rate);
- a local model becomes a provider named `local` and a step: Fallback becomes *Cloud first*, First
  a Custom route with the local step first, and a local model with no key *Local only*;
- `facts` becomes one fact, sent with every message.

The migrations run with `docker compose up -d`, as Ballsdex's own do. Restarting only the bot's
container (`docker restart`) doesn't run them, and aichat then fails to load with a missing column
in the log; `docker compose up -d` puts it right.

Two things change on their own: the bot now answers a reply to one of its messages without a ping,
and plain DMs work without editing Ballsdex (see [Direct messages](#direct-messages)). Both can be
switched off on the Conversation tab. Pictures, songs and speech stay off until you turn them on.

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

1. In the admin panel, open **AI chat settings**. Until something works, the page opens on
   **Setup**.
2. Pick a way to answer chat (the other can be added later, on Providers):
   - **Google AI Studio**: get a free key at <https://aistudio.google.com/apikey> (no credit card,
     just a Google account), paste it and press **Check**. The key is kept only if it works, and
     Check lists the models it reaches. Instead of the key itself you can write `env:NAME` or
     `file:/path`, and aichat reads it from that environment variable or file each time.
   - **A server of your own**: type its address, such as `host.docker.internal:11434` for Ollama
     on the machine the bot's Docker containers run on, and press **Find models**. See
     [Local models](#local-models).
3. Press a **starting preset**: Gemma (free), Gemini (free), Local only or Cloud first. It fills the
   Chat route's steps from the providers you have.
4. Tick **aichat is on** in the bar at the top, and **Save**.
5. Optionally, on **Conversation**: give the bot a voice in **Personality** (you do **not** need to
   tell it its own name or what's collected; that's added from your core settings), add a few
   **facts**, and limit it to some server channels.

## The settings page

**AI chat settings** is one page in tabs. The bar at the top is on every tab: the master switch,
each route's state, and the one **Save** for everything.

| Tab | What's there |
|---|---|
| Setup | Shown until a chat step exists, a check has passed or a turn has been answered. *Show every tab* skips it. |
| Overview | Read only. Each route (on, off or failing, and why); each provider's last check, last answer, last error, whether it's set aside and until when, and for a server of your own whether its model is loaded now; the ways in as they work right now (`/chat` synced with Discord, mentions, replies, plain DMs received or not); today's usage per model; the last 50 turns. |
| Providers | The endpoints aichat talks to, each with a **Check** button. See [Providers](#providers). |
| Routing | One panel per capability: Chat, Image, Song, Speech. See [Routing](#routing). |
| Conversation | Personality, facts, history, reply length, mentions, replies, DMs, allowed channels. |
| Lookups | Which lookups the AI may use; lookup planning; small-context mode; rounds and rows. |
| Limits | The cooldown, the waiting-list door, the daily request limit, back-off, headroom and the daily stop. See [Quota protection](#quota-protection). |
| Advanced | Every built-in number and text; messages and touches; outside lookups (GET and POST) and edit endpoints, both marked danger; a debug footer; export and import. See [Advanced](#advanced). |

A tab with a mistake on it opens by itself after a Save. **A saved key is never shown again**: the
box shows only its last four characters. Leave it empty to keep the key, type a new one to replace
it, or tick *Remove*. A key written as an `env:` or `file:` reference is shown as written.

### Providers

A provider is one endpoint. Add one in the empty row at the bottom and Save.

| Kind | For | Address |
|---|---|---|
| Google AI Studio | chat, pictures, speech, songs (whatever your key reaches) | fixed |
| OpenAI-compatible | chat, pictures, speech: Ollama, LM Studio, llama.cpp, vLLM, LocalAI, Kokoro, or a gateway such as OpenRouter | the `/v1` address |
| ComfyUI | pictures, songs, speech, through a workflow | such as `http://host.docker.internal:8188` |
| Custom HTTP | pictures, songs, speech from any endpoint that makes a file | the URL, which may hold `{prompt}` |

Each has a key (optional for a server of your own), extra headers as JSON (values may be `env:` or
`file:` references too), a timeout, and how many requests it works on at once (1 suits a single
graphics card). An OpenAI-compatible provider also has:

- **Context the server runs, tokens** (4,096): *Check* fills it in from Ollama. Each request is
  kept a quarter under it, leaving the rest for the reply. See
  [Context size](#context-size-set-it-on-the-server).
- **Warm up at start** (on): a one-token request when the bot starts, so the model is loaded before
  anyone is waiting. Only for a server on this machine or its network (`localhost`,
  `host.docker.internal`, a private address or a Compose service name); gateways are left alone.
- **Keep the model loaded**: the server's own default, *N minutes after the last turn* (30), or
  *always*. Sent with each request as `keep_alive`; a server that refuses the field is asked again
  without it.

A Custom HTTP provider has a method, a body template (with `{prompt}` and the
[placeholders](#placeholders)), where the file is in the answer (a path such as `data.0.b64_json`),
and whether that is base64, a URL to fetch, or the whole answer.

**Check** asks the provider what it answers, and shows it beside the row: Google's models (the free
tier's numbers can't be read from the API, so the published ones are used); an OpenAI-compatible
server's models and, from Ollama, the context a loaded model runs with, with a warning when that is
less than the provider is set to; ComfyUI's checkpoints. **Test context** sends a long request and
says whether the server cut it.

### Routing

Each capability has one route: its steps, a pattern for picking among them, and what to do when
every step fails.

- **Preset** fills the steps:
  - **Gemini (free)**: `gemini-3.5-flash-lite`, then `gemini-3.1-flash-lite`. The best replies.
  - **Gemma (free)**: `gemma-4-26b-a4b-it`, then `gemma-4-31b-it`. Many more requests a day.
  - **Local only**: the model on your own server.
  - **Cloud first**: Gemini, then your own model when Google can't answer (a spent quota, an
    error, a line too long to join).
  - **Custom**: your own steps. Editing a route's steps makes it Custom; choosing a preset again
    fills it again.

  Image, Song and Speech have Local only, Cloud first and Custom. Their Cloud first takes Google's
  media models from the Google provider's last *Check*.
- **Pattern**:
  - **Priority**: in order; a step that's full or failing passes the turn to the next.
  - **Crisscross** (chat): whichever step has room soonest.
  - **Round-robin**: each turn starts one step further along.
- **When every step fails** (chat): optionally try the Gemini or Gemma preset's models on the first
  Google provider, then say the route's **message**, or the built-in one.
- **Steps**: a provider, a model (from the list *Check* found, or typed), and its limits: requests
  a minute, input tokens a minute, requests a day (0: none). On a Google step these are Google's
  published free-tier numbers, shown beside it; aichat keeps the Limits tab's headroom below the
  per-minute ones and stops at its share of the daily one. On any other step they are used as
  given. A step's *Settings* hold the rest:

  | Route | Settings |
  |---|---|
  | Chat | temperature, top-p, output cap, thinking (auto, as little as it allows, minimal, low, medium, high), stop sequences, safety (Google), largest request in tokens, request timeout |
  | Image | size, steps, negative prompt, file format, ComfyUI workflow |
  | Song | longest length (60 s), steps, lyrics allowed, lyrics for an instrumental, file format, ComfyUI workflow |
  | Speech | voice, speed, longest length (30 s), file format |

  *More settings* takes anything else as JSON; under `"extra"`, fields added to the request body as
  they are, such as `{"extra": {"min_p": 0.05}}`.

#### Presets in numbers

Google's free tier meters every model separately, per minute and per day, so each free preset is
**two models that share the work**: a turn goes to the first unless it's busy and the other has
room sooner, and a whole turn stays on one model. Google's own limits are in brackets.

| | Gemini | Gemma |
|---|---|---|
| Requests a minute, per model | 13 (15) | 27 (30) |
| Input tokens a minute, per model | 225K (250K) | 14.4K (16K) |
| Largest single request | 225K | 12K |
| Requests a day, per model | stops at 475 (500) | stops at 13,680 (14,400) |
| Conversation memory sent | at most 8K tokens | at most 1.5K tokens |
| Requests per reply | up to 5 | up to 3 |
| List lengths (default / most) | 25 / 100 | 10 / 30 |
| Time allowed per request / per reply | 60 s / 180 s | 45 s / 300 s |

- **Gemini**: about **950 requests a day** between the two. A reply that looks something up costs
  2 requests, so think of it as a few hundred conversations a day.
- **Gemma**: about **27,000 a day**, slower, and the free tier allows only 16K input tokens a
  minute per model while every lookup re-sends the whole conversation. So the steps cap each
  request at 12K, and the turn sends less: a shorter memory, shorter lists, at most 3 requests, and
  it waits for the token allowance to refill rather than failing. Gemma 4 thinks before every
  answer unless told not to, so aichat asks it for the least thinking it allows.

Copy model IDs exactly as *Check* lists them. Google retires IDs over time, so a stale step just
adds a dead entry.

**Web search caveat:** Gemini's Google Search grounding is free only on **Gemini 2.x** models
(~1,500/day), *not* on Gemini 3.x: a grounded call 429s on zero search quota. So with either free
preset, web search falls back to answering without it. A Custom step with a Gemini 2.x model is the
way to get it.

### Conversation

- **Personality**: the bot's voice.
- **Facts**: one item each, with a title, the text, and when it's sent:
  - **Always**: with every message. The page shows what the Always facts cost in tokens, and what
    share of a local model's context that is.
  - **When asked**: kept as a lookup; the AI sees the titles and opens a fact when a question needs
    it. Good for longer notes a small model can't carry on every message.
  - **Off**: kept, not used.
- **History kept per channel, messages** (12) and **History sent, tokens** (0: worked out from the
  model's request size).
- **Reply length**: short, normal or long, which sets the reply's output cap (512, 2,048 or 8,192
  tokens) and adds no instructions. A step's own output cap wins.
- **Answer mentions** and **Answer replies to its messages** (both on): a reply to one of aichat's
  own messages is answered without a ping; a reply to the bot's other messages (spawns, catches) is
  not. When the reply is to an older message, the AI is shown a short quote of it, so it knows which
  one is meant.
- **DMs**: off, `/chat` only, or `/chat` and plain messages (below).
- **Allowed server channels**: channel IDs separated by semicolons; empty allows any channel the bot
  can see. DMs aren't limited by it.

#### Direct messages

`/chat` works in DMs out of the box. Plain DM messages need the bot to receive DM message events,
which **stock Ballsdex doesn't ask Discord for**. With **DMs** on *`/chat` and plain messages* (the
default), aichat adds that intent itself and reconnects each shard once, ten seconds after it loads;
nothing in Ballsdex needs editing. The Overview says whether plain DMs arrive. If the bot can't be
reconnected from a package, the log says so, and the fix is to add `dm_messages=True` to the
`discord.Intents(...)` call in `ballsdex/core/bot.py` (a core edit a `git pull` may revert), or to
answer DMs through `/chat` only.

### Lookups

| Lookup | Default |
|---|---|
| The speaker's collection and copies | always |
| The speaker's balance | when your game has a currency |
| Bot commands | on |
| Facts marked *When asked* | when there are any |
| Stats and search (global) | off |
| Artwork (global) | off |
| Special events (global) | off |
| Web search (Google only) | off |

These don't depend on each other: turning on artwork doesn't turn on stats.

#### Data exposure (off by default)

The global lookups are off until you turn them on, so a curious user can't coax the AI into leaking
things:

- **Stats and search**: look up and search released collectibles' stats (rarity, health, attack,
  capacity).
- **Artwork**: fetch and post a released collectible's artwork in chat.
- **Special events**: list your special events (see below).
- **Web search**: let the AI search the web through Gemini's Google Search grounding.

The player's own data (collection, individual copies, balance) is always available and is
unaffected by these; it is bound to the speaker's Discord ID, so the AI can never be talked into
reading someone else's. Even with the lookups on, only released (enabled) collectibles are ever
exposed, never rare, unreleased or admin-only ones.

#### Special events

With **Special events** on, the AI can list your events — name, emoji, catch phrase, whether
those cards are tradeable, start/end dates, and an `active` flag. `active` uses the *same* window
core uses to decide what can actually spawn, so it matches what players can really catch; an event
with no dates counts as permanently active.

**Events that aren't hidden are all returned**, finished and not-yet-started included, each flagged
accordingly — that's deliberate, so the bot can say "that ended last Tuesday" instead of pretending
an event never existed. It's also why the toggle defaults to off: a non-hidden event you've created
but not announced yet would show up. If you stage events in advance, either keep them `hidden` until
launch (they are *never* listed, toggle or not) or leave this off.

#### Lookup planning (off by default)

With **Lookup planning** on (the Lookups tab), each turn first asks Google's **Gemini Decision 1** which lookup the
message needs. Decision answers multiple-choice and yes/no questions with a confidence for each, and
has its own free quota (200 requests and 50K input tokens a minute, 10,000 requests a day), separate
from the chat models'. aichat acts on an answer only when Decision is at least as sure of it as the **planning
threshold** (85%):

- **Nothing to look up** (greetings, small talk, opinions): the chat model gets no lookup tools that
  turn, which makes the request smaller and keeps the model from wandering into one.
- **The speaker's balance, the events list or the bot's commands**: aichat runs the lookup first
  and adds the result to the message, so the reply takes one chat request instead of two.
- **The speaker's collection or copies**, when no collectible is named and the order, specials-only,
  favourites-only and full-list questions are all settled: the same, with those settings.
- **Anything else** (a When-asked fact included), **or anything Decision isn't sure of**: function
  calling, exactly as with planning off.

The tools still go along with a looked-up result, so the model can call another one if the result
doesn't answer the message. On a small model, a long result is cut to fit the request cap.

Decision reads the newest ~1,200 tokens of the conversation, and a request costs about 1,050 input
tokens, so its per-minute token quota covers about 47 turns a minute. Its requests show in Daily usage as
`gemini-decision-1` and **don't count against the daily request limit**; aichat paces them to the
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

### Local models

A model on your own machine can share the work with Google, or do all of it. aichat talks to it
through the OpenAI-compatible endpoint that [Ollama](https://ollama.com), LM Studio, llama.cpp's
server and vLLM all offer, with the same lookups, history and caps as Gemini. Its replies cost no
Google quota, and its requests show in Daily usage as `<provider>:<model>` (for example
`local:gemma4:e4b`), without counting against the daily request limit.

Add it on Setup (*Find models*) or Providers (kind *OpenAI-compatible*), then put it in the Chat
route: the **Local only** or **Cloud first** preset, or a step of your own. With **Priority**, a
local step first answers whenever it has a free slot and Google takes the overflow; last, it
answers whatever Google can't.

- **At most at once** (1): replies worked on at once. One suits a single graphics card. Up to twice
  that many wait for a slot; past that, a message is turned away like at the waiting-list door, or
  passed to the next step.
- **Timeout** (120 s from Setup): per request. The first request after a while also loads the
  model, unless it's kept loaded.
- **Context the server runs** (4,096; *Check* reads it from Ollama): each request is kept a
  quarter under it, leaving the rest for the reply. From 16,384 up, a turn gets five rounds and
  longer lookups; under it, three. Under 8,192, small-context mode (on the Lookups tab) offers only
  the lookups a message's words point at, with short descriptions.

**Gemma 4 is asked not to reason**, as on Google: a local Gemma 4 thinks before every answer unless
told not to, which on `gemma4:e4b` meant about 900 output tokens a reply that nobody saw, and a
slower answer. aichat sends `reasoning_effort: none` for it; a server that refuses that is asked
again without it, and isn't sent it again. Other models keep their own default. Advanced's
*Thinking* group changes which models get which level.

**Loaded when the bot starts, and kept loaded.** With *Warm up at start* on, a server on this
machine or its network gets a one-token request when the bot starts, so it loads the model before
anyone is waiting, and the log says how long that took. Ollama unloads a model after five minutes
unused, and loading `gemma4:e4b` took 38 seconds on the first test machine; *Keep the model loaded*
(30 minutes after the last turn by default, or always) asks it to hold the model longer. The model
holds its graphics memory for that long. The Overview shows whether it's loaded now.

Local turns run beside Google's queue, not in it, so a slow local reply never holds up a Google one.
Lookup planning and web search are Google features and are left out of local turns.

#### Which model, on what hardware

[Gemma 4](https://ollama.com/library/gemma4) is a good start: it supports tool calling, and it's
the family the Gemma preset already uses. Sizes are approximate; `ollama ps` shows whether a loaded
model fits on the GPU (`100% GPU`) or spills onto the CPU, which is much slower.

| Hardware | Model | Preset |
|---|---|---|
| No graphics card | Google only. A CPU can run `gemma4:e2b`, but a reply takes tens of seconds. | none, or Cloud first at most |
| 8–16 GB graphics card | `gemma4:e4b` (about 10 GB) | Cloud first |
| 24 GB or more | `gemma4:26b` (about 18 GB, quick: 4B parameters active per token) or `gemma4:31b` (about 20 GB, slower) | Local only, or a local step first |

#### Context size: set it on the server

**Ollama runs a model with only 4K tokens of context on a graphics card under 24 GB**, unless told
otherwise, and quietly cuts a longer request down to fit: the reply then forgets the start of the
conversation. So either start Ollama with a bigger context and set the provider's context to
match, or leave both at 4,096:

- Linux: `OLLAMA_CONTEXT_LENGTH=8192 ollama serve`, or `Environment="OLLAMA_CONTEXT_LENGTH=8192"` in
  its systemd service.
- Windows and macOS: set `OLLAMA_CONTEXT_LENGTH` to `8192` as a user environment variable, then quit
  Ollama from the tray or menu bar and start it again.

*Check* reads the context a loaded model runs with and warns when it's less than the provider is
set to; *Test context* sends a long request and says whether it was cut. `ollama ps` shows it too.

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
[ZenMux](https://zenmux.ai) (`https://zenmux.ai/api/v1`) speak the same protocol: add one as an
OpenAI-compatible provider with the gateway's key, and use its model ID in the step. Unlike your
own server, they have limits, so put them on the step:

- **Requests a minute**: OpenRouter's free models allow 20.
- **Requests a day**: OpenRouter's free models allow 50 a day, or 1,000 once you've bought $10 of
  credits; for a paid model, whatever keeps you inside your spending limit. aichat's day ends at
  midnight US Pacific, like Google's; OpenRouter's at midnight UTC.

When a limit is reached, or the gateway refuses, the next step answers.

### Pictures, songs and speech (off by default)

The Image, Song and Speech routes are off until you turn one on and give it a step. Then the chat
model gets a tool for it (`make_image`, `make_song`, `say_aloud`) and uses it when someone asks for
a picture, a song or something read aloud, through any of the four ways in. There is no new
command. The reply goes out first; "Working on it…" follows, and is edited into the file when it's
ready. A file over Discord's 10 MB limit is refused, and the next step is tried.

**Find** (on Setup, or the Image, Song and Speech panels) looks for servers already running on this
machine, at `host.docker.internal` and `localhost`, or at an address you type, and offers a route
with ready steps in one click:

| Server | Port | Gives |
|---|---|---|
| [ComfyUI](https://github.com/comfyanonymous/ComfyUI) | 8188 | an Image step for each Stable Diffusion checkpoint, with a ready workflow; a Song step when ACE-Step's nodes and checkpoint are there |
| [Kokoro-FastAPI](https://github.com/remsky/Kokoro-FastAPI) | 8880 | a Speech step, with its voices |
| [LocalAI](https://localai.io) | 8080 | an Image or Speech step for each model named for pictures or speech |

Nothing is downloaded or installed: Find only offers what is already there.

What each kind of provider does for media:

- **OpenAI-compatible**: `POST /images/generations` (base64, or a URL to fetch) and
  `POST /audio/speech`, as LocalAI, Kokoro-FastAPI and the hosted APIs answer.
- **ComfyUI**: the step's workflow, in ComfyUI's API format (as ComfyUI exports it for the API), with the
  placeholders below filled in. aichat queues it, waits for it and fetches the file.
- **Custom HTTP**: the provider's method, URL and body template, and the file where the provider
  says it is.
- **Google**: an image model (`imagen-…`, or a Gemini image model) or a speech model, if your key
  reaches one; *Check* lists them. Google's raw speech audio is wrapped as a WAV file.

#### Placeholders

Workflows, body templates and Custom HTTP URLs can hold these. A text that is only a placeholder,
such as `"{seed}"`, becomes the value itself, so a number stays a number. Other `{names}` are left
as they are.

| Placeholder | Is |
|---|---|
| `{prompt}` | what to make, as the AI described it |
| `{text}` | the words to read aloud, cut to the longest length |
| `{lyrics}` | a song's lyrics, or the step's *lyrics for an instrumental* |
| `{negative}` | the step's negative prompt |
| `{seed}` | a random seed |
| `{width}`, `{height}`, `{size}` | the step's size, such as 1024, 1024 and `1024x1024` |
| `{steps}` | the step's sampling steps (20) |
| `{seconds}` | a song's length (at most the step's longest, 60 s), or speech's longest (30 s) |
| `{voice}`, `{speed}` | the step's voice and speed |
| `{format}` | the file format: `png`, `flac` or `mp3` unless the step says otherwise |
| `{model}` | the step's model |

#### Guards

Each media route has its own, in its panel:

| | Image | Song | Speech |
|---|---|---|---|
| Per person per day | 5 | 2 | 20 |
| Whole bot per day | 100 | 20 | 300 |
| Cooldown per person, seconds | 60 | 300 | 30 |
| Longest wait in line before "busy", seconds | 120 | 300 | 60 |

- **Who may use it**: everyone, or only members with Manage Messages.
- **Blocked words**: a built-in list, plus your own, one per line. A prompt with one is refused.
- **Free the GPU first** (on): before a job, a chat model on a server on this machine is unloaded,
  and after a ComfyUI job ComfyUI lets go of its own models, so a home graphics card never has to
  hold both.
- **Say "working on it"** (on).

Each job is a turn record of its own, on the Overview.

### Advanced

Every built-in number and text the code uses, in groups, each showing its value now, with *Reset*
beside it and a mark when it's changed: the system prompt's lines and their order, each lookup's
description (the names stay), request sizes and timeouts, the token estimate, back-off and pacing,
thinking levels by model, the reply lengths, and how long turn records are kept (30 days). A change
counts from the bot's next turn, without a restart; a value that can't be used falls back to its
default, with a warning in the log. Only changed values are stored.

- **Debug footer**: in the channels listed, each reply ends with `-# model · seconds`.
- **Messages and touches**:
  - **The bot's texts**, each one editable: the daily-budget line, `/chat`'s refusals (too soon,
    still answering, waiting list full, not set up, DMs off, wrong channel, a quiet server, nothing
    said), `/forget`'s answer, and the media lines ("Working on it…", too much being made). An emptied
    text is the default again.
  - **Reactions**: the one put on a message that came too soon (⏳; empty for none), and one put on
    the message being answered while the bot works (none by default; 💭, say), taken off after.
  - **Show typing…** while answering a mention, reply or DM (on).
  - **Answer as a reply to the message** (off): the answer to a mention, reply or DM is a Discord
    reply to it, without a ping.
  - **Post pictures, songs and speech as spoilers** (off).
  - **Servers where it stays quiet**: server IDs; mentions and replies there are left alone, and
    `/chat` says so.
  - **Personality by server**: `{"server ID": "personality"}`, used on that server instead of the
    Conversation tab's.
- **Outside lookups**: endpoints of your own the AI may read, each a lookup. A JSON list;
  each item has a `name`, a `description` (how the AI knows when to use it), a `url` whose host is
  fixed (parameters go after it), the `params` the AI may fill in, a `timeout` (1–60 s, 10 by
  default) and `keep`, the characters of the answer kept (2,000 by default). Optional: `headers`
  (a value may be an `env:` or `file:` reference, so a token stays out of the settings), `per_day`
  (how many calls a day; none for GET unless you set one) and `"on": false` to switch one off.
  aichat doesn't follow redirects and fills in only the named parameters, URL-encoded:

  ```json
  [{"name": "weather", "description": "Today's weather in a city.",
    "url": "https://example.com/weather?city={city}", "params": {"city": "The city."},
    "timeout": 10, "keep": 2000}]
  ```

  **POST** is for an endpoint that takes its question as a body, such as a search API. Its `url` is
  fixed (no parameters in it); the parameters go in a `body` template, a JSON object whose strings
  may hold `{name}` (each value goes in as a JSON string, so it can't change the body's shape; with
  no template, the body is `{"name": "value"}` for each parameter). It needs `"reads_only": true`,
  your word that the endpoint only reads: aichat's lookups never change anything, and a POST is the
  one way in where that rests on you. It may be called `per_day` times a day (100 by default, up to
  10,000). Every outside call is logged with what was sent (`Outside lookup stock: POST shop.example
  answered 200, 412 bytes in 0.3 s; sent item='rope'`) and counted in Daily usage as
  `outside:<name>`:

  ```json
  [{"name": "stock", "description": "Whether the shop has an item in stock.",
    "url": "https://shop.example/api/search", "method": "POST", "reads_only": true,
    "params": {"item": "The item."}, "body": {"query": {"text": "{item}"}, "limit": 5},
    "headers": {"Authorization": "env:SHOP_TOKEN"}, "per_day": 200}]
  ```

  Outside lookups are marked **danger** on the page: an answer goes to the AI as it comes, so text
  in it can try to steer the AI (prompt injection). What that can reach is what you gave it: the
  speaker's own lookups, the switched-on global ones, your other outside lookups and, if on, your
  edit endpoints. aichat itself still can't change the game's data, and a lookup runs no code on
  the bot's machine. List only endpoints whose answers you trust.

- **Allow edit endpoints** (off, marked **danger**): lets the outside lookups marked
  `"reads_only": false` run. An edit endpoint is a `POST`, `PUT` or `PATCH` to an endpoint of yours
  that changes something (renaming a team on your site, say), called when the AI decides a message
  asks for it. It's written like a POST lookup, and the AI is told it changes something and to use
  it only when asked for exactly that. Its toggles, each settable:
  - `who`: `"managers"` by default (members with Manage Messages, so not in DMs), or `"everyone"`;
  - `per_person`: calls a person a day (5 by default; 0 is no cap);
  - `per_day`: calls in all a day (20 by default).

  With the switch off, edit endpoints are never offered, whatever the list says. Each call is
  logged as a warning, with who asked (`Edit endpoint rename: PATCH site.example answered 200,
  31 bytes in 0.2 s; sent name='Bolts'; asked by <@123>`):

  ```json
  [{"name": "rename_team", "description": "Renames the speaker's team on the website.",
    "url": "https://site.example/api/team", "method": "PATCH", "reads_only": false,
    "params": {"name": "The new name."}, "headers": {"Authorization": "env:SITE_TOKEN"},
    "who": "everyone", "per_person": 2}]
  ```

**Export** saves every setting, provider, route, step and fact as JSON, with keys left out (and any
header value that isn't an `env:` or `file:` reference emptied), so the file can be shared.
**Import** puts a file back: providers are matched by name and keep their keys, routes take the
file's steps, and facts are replaced. A file with a mistake changes nothing.

### Quota protection

The steps' limits set the per-model pacing and the daily stop (see [Routing](#routing)); the
**Limits** tab adds to them. What the bot has actually spent, in requests and in input and output
tokens, is under **Daily usage**.

**Request pacing** spaces out the actual API calls across every server this bot is in: on a Google
step, the Limits tab's headroom (90%) below Google's per-minute limit, so 13 a minute on Gemini and
27 on Gemma; on any other step, its own requests a minute.

**It counts API requests, not replies.** A reply costs one request, plus one more for every round of
lookups — so a reply that looks something up in your data typically costs 2, and a question that
chains several lookups can cost 4 or 5. Budget for the requests, not the conversations.

It is also **per model**. The free tier meters each model ID separately, so two Google steps are
two independent buckets. A model that answers with a per-minute 429 anyway (something else is using
the same key, say) is left alone for as long as the error asks, up to a minute, so the next turn
goes to another step. A step that fails on the server's side (a 5xx, or no answer in time) is set
aside for **Back-off after server errors** (1, 2, 5 and 15 minutes, one more each time it fails
again in a row) and tried after the others meanwhile. One answer puts it straight back. Nothing
waits for it: if it's the only one left, it's still tried.

**Token pacing** (where a step has input tokens a minute) counts the input tokens sent to each
model in the last minute, and holds a request until it fits. Each request is sized before it is
sent, from an estimate that counts digits one by one (Gemma's tokenizer gives every digit its own
token), and the count the server reports afterwards corrects the estimate as the bot runs. A lookup
whose result would push the next request past the step's largest request is cut short to fit,
keeping its first rows (the list is already sorted by what was asked) and telling the AI how many
were left out. On Gemma, which re-sends the whole conversation on each lookup, this is what keeps a
"list all my cards" from turning into a request the free tier can never accept.

**The waiting-list door: Longest wait in line for chat** (60 s). Replies are made one at a time per
provider, so a busy moment builds a line, and on a free key the line moves at the pace of the quota.
The bot estimates how long a new message would wait (turns ahead of it, times how long a turn is
taking: measured, or what the pacing allows, whichever is slower) and, past this, turns it away: a
⏳ on a mention, a quiet note on `/chat`. That doesn't use up the person's cooldown, so they can try
again as soon as the line is shorter. 0 turns the door off; the queue of 30 still applies. With
Priority, a full Google line passes the turn to the next step instead, if there is one.

**The daily stop** stops sending to a Google model once it has made the Limits tab's share (95%) of
its requests a day: 475 on Gemini and 13,680 on Gemma, leaving room for anything else on the key.
The other steps carry on; when all have stopped, the bot answers with its "back tomorrow" line
until Pacific midnight. On any other step, its own requests a day is where it stops.

**Daily exhaustion is handled separately**, because it's a different problem: a model that has
spent its daily allowance will keep saying so until the quota resets, and no amount of pacing helps.
When a model reports its *daily* quota gone, the bot remembers and sorts it last for the rest of the
day, so a turn doesn't open with a request that can only be rejected. Per-minute 429s are
deliberately not treated this way: those mean "wait a moment", not "come back tomorrow". This is
kept in the database, so it survives a restart, and expires by itself at Pacific midnight. An
exhausted model is *demoted, never dropped*: if it answers after all, the flag is cleared on the
spot. Once **every** model is flagged, the bot answers with the "back tomorrow" line without making
a request, and one turn every 30 minutes still tries, so the bot comes back by itself if a flag was
wrong or you raised your quota mid-day. **Daily usage** shows which models are flagged.

**Cooldown per person** (10 s) is the minimum gap between one person's messages, across every way
in: one shared budget per person, so no way in is the cheap one. Messages sent too soon get a ⏳
reaction, `/chat` a quiet note; neither costs a request. 0 turns it off. Separately, **each person
can have only one message waiting at a time**, so one fast talker can't line up several turns ahead
of everybody else. A message the bot ignores (in a channel it isn't allowed in) gets no reaction and
doesn't use up the cooldown. This one is about **fairness, not quota**: the pacing already keeps the
bot under your per-minute quota.

**Chat requests per day, all models** (0: no limit) stops the bot after that many Google chat
requests in a day, replying with a friendly "back tomorrow" line rather than failing. Steps that
aren't Google's, and lookup planning, don't count. The count is stored in the database, so it
survives a restart, and it resets at midnight US Pacific, when Google's free daily quotas do. It is
checked when a turn starts, so messages waiting in the line when it runs out get the "back
tomorrow" line; the one turn already running may finish, so it can overshoot by a few requests. It
is **global to the bot, not per Discord server**: it protects your API key, which all your servers
share.

## The log

Every turn writes one line to the bot's log, under `ballsdex.packages.aichat`:

```
Turn for alice (google) done in 35.2 s: answered by gemma-4-31b-it (after gemma-4-26b-a4b-it 503); 2 requests, lookups none, 1,412 in / 96 out tokens, plan: nothing to look up (chat at 0.94), in 0.31 s
Turn for bob (local) done in 9.1 s: answered by local:gemma4:e4b; 2 requests, lookups get_my_balance, 2,950 in / 41 out tokens, plan: not asked (local)
```

- In brackets: the provider whose line the turn ran in.
- `answered by`: the model whose reply was sent, `+search` when it searched the web; a step that
  isn't Google's shows as `<provider>:<model>`. The models that failed before it follow, each with
  why: the HTTP status (`503`, `429`, `429 daily`, `400`), `timeout`, `too large` (over the request
  cap) or the network error.
- `requests` counts every request, the failed ones too; the tokens are Google's or the server's
  own count where it gave one. `(1 came back empty)`: a reply with neither text nor a lookup,
  which is asked again once.
- `lookups`: the lookups the answering model used, in order; `(planned)` marks one lookup planning
  ran first.
- `gave up` instead of `done`: every round was used up, or the reply came back empty twice, and
  the user got the "tangled up" apology.
- When no model answers, the line is a warning, `failed` or `was cancelled (job timeout?)`, ending
  in `not answered (…)` with every failure.

The same turn is kept as a **turn record**: way in, server, outcome, who answered and who failed,
requests, empty replies, lookups, tokens, seconds and any file made. The Overview shows the last
50, and **Turns** in the admin panel all of them, for 30 days (Advanced changes how long). A media
job that fails logs each step's reason.

In the admin panel, **AI chat messages** shows each stored reply's model, and can be filtered by it.

## Development

The tests run the real package against stand-ins for Ballsdex core (`tests/stubs/`), a throwaway
SQLite database, a fake Gemini and a stand-in OpenAI-compatible server, so no bot, key or network
is needed:

```
uv run --group dev pytest
```

Two scripts check the caps against reality:

- `scripts/measure_tokens.py` runs the real client under each free preset against a dummy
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
