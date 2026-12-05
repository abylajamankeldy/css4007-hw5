# HW5 — My LangGraph helpdesk

- **Name:** _Amankeldy Abylaj_
- **Repository:** _https://github.com/abylajamankeldy/css4007-hw5.git_
- **Model and provider used for Parts 2–3:** `openai/gpt-oss-120b` via Groq (OpenAI-compatible endpoint `https://api.groq.com/openai/v1`)
- **Python:** 3.13. Package versions: `requirements.txt`.

Setup and exact commands: [README.md](README.md). Logs: [outputs/](outputs/).

### Where to find what (quick map)

| Part | What it shows | Code | Evidence |
| --- | --- | --- | --- |
| 1 | A graph with no model: rules choose the route | `helpdesk/part1_graph.py` | S01–S05, `tests/test_routing.py` |
| 2 | The model **requests** tools, my code **executes** them, loop limit 4 | `helpdesk/agent.py`, `helpdesk/tools.py` | S06–S09, S14, `tests/test_agent_loop.py`, `tests/test_tools.py` |
| 3 | Two memories: conversation (`thread_id`) and user (`user_id`) | `helpdesk/storage.py`, `load_memory` in `agent.py` | S10–S13, `tests/test_memory.py` |
| 4 | How to run, test and check everything | `README.md`, `tests/`, `.github/workflows/tests.yml` | 30 tests, CI on Ubuntu and Windows |

Pictures: `figures/` (drawn by `python make_figures.py` from the logs and the code).

---

## Part 1 — How the graph works

![Part 1 routes](figures/fig1_part1_routes.png)

- `read_request` finds topics → the router picks **one** help node → `END`. No model, only `if`.
- Rule (first match wins):

```math
\text{route} = \begin{cases} \texttt{wifi\_help} & \text{if wifi} \in \text{topics} \\ \texttt{password\_help} & \text{else if password} \in \text{topics} \\ \texttt{other\_help} & \text{otherwise} \end{cases}
```

- S04: two topics, the password part is lost → my change S05: $`|\text{topics}| > 1 \Rightarrow`$ `clarify_problem`.
- A node returns **changes** to the state; the router only returns a **name**.

<details>
<summary>Part 1 — full answer (state, predictions, the change)</summary>

Code: `helpdesk/part1_graph.py`. No model; every decision is a Python `if`.

### My graph and state

```mermaid
graph TD
  START([START]) --> read_request
  read_request -. "route_request()" .-> wifi_help
  read_request -. "route_request()" .-> password_help
  read_request -. "route_request()" .-> other_help
  wifi_help --> END([END])
  password_help --> END
  other_help --> END
```

State (`Part1State`, a `TypedDict`):

| Field | Written by | Meaning |
| --- | --- | --- |
| `message` | the input (`app.invoke({"message": ...})`) | the user's original message, never changed |
| `category` | `read_request` | `wifi`, `password` or `other` (first rule that matches) |
| `topics_found` | `read_request` | every topic keyword present, e.g. `["wifi", "password"]` (used by the changed graph) |
| `reply` | one help node | the answer shown to the user |

**1. What does each node read and change?**

| Node | Reads | Changes |
| --- | --- | --- |
| `read_request` | `message` (lower-cased) and the keyword lists `topic_aliases` from `data/helpdesk.json` | `category`, `topics_found` |
| `wifi_help` | `data/helpdesk.json` → `instructions.wifi` | `reply` |
| `password_help` | `data/helpdesk.json` → `instructions.password` | `reply` |
| `other_help` | nothing | `reply` (asks: Wi-Fi or password?) |

**2. Node update vs conditional edge.** A node returns a *dict*, e.g. `{"category": "wifi"}`;
LangGraph merges it into the state. That is **data**. The conditional edge `route_request(state)`
returns a *node name*, e.g. `"wifi_help"`; it does not change the state. That is **control flow**:
it only decides which node runs next.

**3. What does the next node receive?** The **whole current state** after the merge, not only the
previous update. In the S01 trace, `wifi_help` runs with
`{"message": ..., "category": "wifi", "topics_found": [...]}`; `message` came from the input, not
from `read_request`.

**4. START, END, compile.** `START` is the virtual entry: the input dict becomes the first state and
the edge `START → read_request` says which node runs first. `END` is the virtual exit: when a node
leads to `END` the run stops and `invoke()` returns the final state. `graph.compile()` checks the
description (all edges lead to existing nodes, START is connected) and turns it into a runnable
object with `.invoke()` and `.stream()`; a `StateGraph` cannot run before it is compiled.

### Predictions before running

Rules in order: contains `wifi`/`wi-fi` → `wifi_help`; else contains `password` → `password_help`;
else `other_help`. The message is lower-cased first.

| Message | Predicted route | Actual route | What I learned |
| --- | --- | --- | --- |
| I cannot connect to Wi-Fi. | read_request → wifi_help | read_request → wifi_help ([S01](outputs/S01.md)) | `wi-fi` alias matches after lower-casing |
| I forgot my PASSWORD. | read_request → password_help | read_request → password_help ([S02](outputs/S02.md)) | `lower()` makes the rule case-insensitive |
| My laptop screen is broken. | read_request → other_help | read_request → other_help ([S03](outputs/S03.md)) | no rule matches → fallback asks Wi-Fi or password |
| My Wi-Fi password does not work. | read_request → wifi_help | read_request → wifi_help ([S04](outputs/S04.md)) | both topics found, but rule 1 is checked first, so the password part is silently ignored |

All four actual routes matched the predictions. The state after each node is in each log.

**Both topics.** `read_request` finds `["wifi", "password"]` but sets `category = "wifi"` because the
`if "wifi"` rule comes before `elif "password"`. The user gets Wi-Fi steps although the problem may
be the password. The **order of the rules** causes this.

### My change to the graph

```mermaid
graph TD
  START([START]) --> read_request
  read_request -. "route_request_with_clarification()" .-> wifi_help
  read_request -.-> password_help
  read_request -.-> other_help
  read_request -. "2 topics found" .-> clarify_problem
  wifi_help --> END([END])
  password_help --> END
  other_help --> END
  clarify_problem --> END
```

`build_part1_graph("with_clarification")` adds the node `clarify_problem` and uses
`route_request_with_clarification`, which first checks `len(topics_found) > 1`. `read_request`
itself is unchanged.

New trace for "My Wi-Fi password does not work." ([S05](outputs/S05.md)):

| step | node | state after node |
| --- | --- | --- |
| 1 | read_request | `category: "wifi"`, `topics_found: ["wifi", "password"]` |
| 2 | clarify_problem | `category: "needs_clarification"`, `reply: "...Is the problem connecting to Wi-Fi, or recovering your account password? Which one should we solve first?"` |

Route: `START → read_request → clarify_problem → END` instead of `→ wifi_help`. A different node
runs, not just a different sentence.

**What LangGraph controls:** running nodes in order, merging each returned update into the state,
calling the routing function after `read_request` and jumping to the node it names, stopping at
`END`, and streaming the steps (`stream_mode="updates"`) for the trace.
**What my functions decide:** the category (`read_request`), the next node (`route_request…`) and
the reply text (help nodes). No model decides anything in Part 1.

---

</details>

## Part 2 — Model and tools

![Agent loop](figures/fig2_agent_loop.png)

- The model only **requests** (`tool_calls`); `tools_node` (my code) **executes** and can refuse.
- Program adds what the model must not choose: `user_id`, `thread_id`, `status_profile`, store.
- Loop stops by itself:

```math
\text{next} = \begin{cases} \texttt{END} & \text{no tool\_calls} \\ \texttt{loop\_limit} & \text{tool\_rounds} \ge 4 \\ \texttt{tools} & \text{otherwise} \end{cases}
```

- A ticket file is written only if everything is there:

```math
\text{created} \iff \text{topic} \land \text{summary} \neq \varnothing \land \text{steps} \neq \varnothing \land \lnot\,\text{secret}
```

![Three snapshots](figures/fig3_snapshots.png)

- Same message, only the snapshot changes → different path. `unknown` ≠ operational.

<details>
<summary>Part 2 — full answer (tools, loop, S06 trace, S06–S08 table)</summary>

Code: `helpdesk/tools.py` (tools), `helpdesk/agent.py` (graph).

### Tools

| Tool | Model gives | Our program adds | Returns |
| --- | --- | --- | --- |
| `find_instructions` | `topic` | — | steps + `instruction_id` from `helpdesk.json` |
| `check_service_status` | `service` | `status_profile` (chosen at start) | `operational` / `outage` / `unknown` + message |
| `prepare_ticket` | `category`, `summary`, `steps_tried` | `user_id`, `thread_id`, `status_profile`, `service_status` (from an earlier status result, else `not_checked`) | writes `outputs/tickets/DRAFT-….json`, or `created: false` + what is missing |
| `remember_preference` (Part 3) | `language` | `user_id`, store | saves the preference |

Each tool is a plain function and works without the agent: `python -m helpdesk.tools`
(output saved in [outputs/tools_direct.txt](outputs/tools_direct.txt)); also `tests/test_tools.py`.
`prepare_ticket` refuses to write a draft without a problem description and steps
(`ticket_policy.unknown_information`) and refuses text that looks like a password.

### The execution loop

```mermaid
graph TD
  START([START]) --> load_memory
  load_memory --> agent
  agent -. "tool_calls and rounds < 4" .-> tools
  tools --> agent
  agent -. "no tool_calls" .-> END([END])
  agent -. "tool_calls and rounds = 4" .-> loop_limit
  loop_limit --> END
```

1. `agent` sends the system prompt + all messages to the model.
2. The model answers with an `AIMessage`. If it contains `tool_calls` (name + JSON arguments),
   that is a **request**, nothing has run yet.
3. `route_after_agent` sees the request and goes to `tools`.
4. `tools_node` (my Python code) runs each requested function and appends a `ToolMessage` with the
   result.
5. Back to `agent`: the model now sees the result and either requests another tool or answers.

**Loop limit.** `MAX_TOOL_ROUNDS = 4` in `agent.py`. `tools_node` increments `tool_rounds`;
`route_after_agent` sends the run to `loop_limit` instead of `tools` once 4 rounds were used.
`loop_limit` answers the pending calls with "not executed" (the API needs a result for every call)
and ends the turn with an honest message. `tool_rounds` is reset to 0 at the start of every user
message. Second safety net: LangGraph `recursion_limit=25` in `run_turn`.
Tested in `test_loop_limit_stops_endless_tool_requests` with a fake model that always asks for a tool.

**1. How does the graph decide between running a tool and ending?** `route_after_agent` looks at the
last message: no `tool_calls` → `END`; `tool_calls` and fewer than 4 rounds → `tools`; otherwise
`loop_limit`. The function is mine; what it reacts to is produced by the model.

**2. Who requests, who executes?** The **model** only requests: it returns text describing a call.
**`tools_node`** (my code) executes it. The model cannot run code, choose the user or the status
snapshot; those come from the session (`config["configurable"]`).

**3. What changes in the state after a tool result?** `messages` gets a `ToolMessage` appended
(reducer `add_messages`, so nothing is overwritten); `tool_rounds` +1; `service_status_seen`
records the status (e.g. `{"wifi": "operational"}`); `last_ticket_file` if a draft was saved;
`sources` lists what was read. On the next `agent` call the model sees the longer message list.

**4. Difference from Part 1.** In Part 1 the route is fixed by my `if` rules and I can predict it
from the text alone. In Part 2 the graph has the same few edges, but the path (which tools, how
many rounds, whether a ticket is made) is decided at run time by the model's output and by the
tool **results**. The same message gives different paths with different snapshots (S06/S07/S08).

### Actual run with several tools

S06, second message ([outputs/S06.md](outputs/S06.md)), snapshot `normal`:

> I enabled Wi-Fi and forgot the saved network, but Campus-Demo still will not connect. Check whether Wi-Fi is down. If it is operating, prepare a ticket about this problem.

| step | node | what happened |
| --- | --- | --- |
| 1 | `load_memory` | 4 earlier messages of thread `s06` loaded; no user preference |
| 2 | `agent` | model **requests** `check_service_status({"service": "wifi"})` |
| 3 | `tools` | my code runs it with `status_profile="normal"` → `status: "operational"` |
| 4 | `agent` | model **requests** `prepare_ticket({"category": "wifi", "summary": "Campus-Demo network will not connect…", "steps_tried": ["Enabled Wi-Fi", "Forgot the saved network"]})` |
| 5 | `tools` | my code adds `user_id`, `thread_id` and `service_status="operational"` (taken from step 3, not from the model) and writes `outputs/tickets/DRAFT-20261109-165904-300E.json` |
| 6 | `agent` | model answers with text → `END` (2 tool rounds) |

Final answer (short): "The Wi-Fi service is **operational**. I've prepared a local draft ticket…" with the problem and the two steps.

### Same request, three snapshots

| Scenario | Snapshot | Tools requested | Ticket? | Reply (short) |
| --- | --- | --- | --- | --- |
| S06 | `normal` | `check_service_status` → `prepare_ticket` | yes, `DRAFT-…-300E.json` | "Wi-Fi is operational, I prepared a local draft ticket." |
| S07 | `wifi_outage` | `check_service_status` | no | "Wi-Fi has an outage, so I won't create a ticket now." |
| S08 | `status_unavailable` | `check_service_status` | no | "Status is **unknown**, I can't confirm Wi-Fi is up; should I still draft a ticket?" |

Same message, same code — only the snapshot (chosen by the program, not by the model) changed, and the
tool **result** changed the path. In S08 `unknown` is not treated as "operating".

---

</details>

## Part 3 — Memory

![Two memories](figures/fig4_memory.png)

- **Conversation memory** = state of one chat, key `thread_id`, file `conversations.sqlite`.
- **User memory** = facts about the person, key `("users", user_id)`, file `user_memory.sqlite`.

```math
\text{history} = f(\text{thread\_id}) \qquad \text{reply\_language} = g(\text{user\_id})
```

- S11: new **process** → still remembers (SQLite on disk). S12: new **thread** → language still Kazakh. S13: other **user** → nothing.

<details>
<summary>Part 3 — full answer</summary>

Code: `helpdesk/storage.py`, `load_memory` and `remember_preference` in `helpdesk/agent.py`.

**Conversation memory** = the graph state of one thread: all messages (user, model, tool results),
`service_status_seen`, `last_ticket_file`. The checkpointer **`SqliteSaver`** saves it to
`local-storage/conversations.sqlite` after every step, keyed by `thread_id`. When a message
arrives with the same `thread_id`, LangGraph loads the saved state first and appends the new
message, so the model sees the whole conversation — also after the program was closed.
"The current problem" and "steps already tried" are inside these saved messages.

**User memory** = the preference `{"reply_language": "Kazakh"}` in **`SqliteStore`**
(`local-storage/user_memory.sqlite`), namespace `("users", user_id)`, key `preferences`.
It is written only by the `remember_preference` tool (the model decides to call it when the user
asks; the program supplies `user_id`). `load_memory` reads it at the start of every turn and puts
it into the system prompt. Nothing is hard-coded or loaded from `demo_users.json`.

**`thread_id` vs user identifier.** `thread_id` identifies **one conversation** (one checkpoint
history). `user_id` identifies **a person**. One user can have many threads. The checkpointer is
keyed by `thread_id`; the store is keyed by `user_id`. A new thread starts with no messages, but
the same user's preference is still found. Both ids are given on the command line
(`--user`, `--thread`), never chosen by the model.

**Retrieval vs memory.** Looking up Wi-Fi instructions is **retrieval**: the answer comes from a
fixed reference file that is the same for every user, is not changed by the conversation, and is
fetched on demand by topic. Recalling the chosen language is **memory**: the app learned it from
this user's own message, wrote it, and reads it back later; another user has different (or no)
memory.

Every log has a "Sources used in this turn" list that shows what was read from user memory, from
the conversation checkpoint and from the reference files.

| Situation | Command used | Log file | What happened |
| --- | --- | --- | --- |
| Refer to an earlier message | `python -m helpdesk.run_scenarios S10` | [S10](outputs/S10.md) | 2nd message loaded 4 earlier messages of thread `s10`; the model listed the steps from the first message (enabled Wi-Fi, forgot the network) without any tool. |
| Close, restart and resume | `python -m helpdesk.run_scenarios S11` (second message runs in a new process) | [S11](outputs/S11.md) | 1st message (pid 5144): `remember_preference(Kazakh)`, status check, ticket. 2nd message in a **new process** (pid 10132), same thread: 8 earlier messages loaded from SQLite, answer in Kazakh with the same problem and steps. |
| Same user, new conversation | `python -m helpdesk.run_scenarios S12` | [S12](outputs/S12.md) | thread `preference-a2` loaded **0** earlier messages, but user memory gave `reply_language=Kazakh`; the answer is in Kazakh. |
| Different user | `python -m helpdesk.run_scenarios S13` | [S13](outputs/S13.md) | `demo-user-a` saved Kazakh; `demo-user-b` read namespace `('users', 'demo-user-b')` → nothing saved; answer: "No, you haven't provided a preferred language". |

Manual version of the restart (each line is a separate process):

```bash
python -m helpdesk.cli say --user demo-user-a --thread restart-a "Please remember that I prefer replies in Kazakh. My issue is Wi-Fi. I enabled it and tried reconnecting, but it still fails."
python -m helpdesk.cli say --user demo-user-a --thread restart-a "Which problem and steps did we discuss?"
python -m helpdesk.cli say --user demo-user-a --thread new-thread "Which language did I ask you to use?"
python -m helpdesk.cli say --user demo-user-b --thread b-1 "Have I told you a preferred language or a previous problem?"
```

---

</details>

## Part 4 — Running and checking my work

![Tests](figures/fig5_tests.png)

### Step 1 — Install (once)

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1        # Windows PowerShell   (Linux/macOS: source .venv/bin/activate)
python -m pip install -r requirements.txt
```

Python 3.13. Exact versions: `requirements.txt` (pinned) and `requirements-lock.txt` (full `pip freeze`).

### Step 2 — Part 1 (no key needed)

```bash
python -m helpdesk.run_scenarios S01 S02 S03 S04 S05
```

### Step 3 — Parts 2–3 with the real model

Copy `.env.example` to `.env` and fill it in (README section 2): `OPENAI_API_KEY=…`, `OPENAI_BASE_URL=https://api.groq.com/openai/v1`,
`MODEL_NAME=openai/gpt-oss-120b`. Then:

```bash
python -m helpdesk.run_scenarios S06 S07 S08 S09 S10 S11 S12 S13 S14
```

Each scenario first deletes `local-storage/scenarios/`, so every run starts from empty memory.
Logs are written to `outputs/S06.md … S14.md`.

### Step 4 — Memory files and reset

- conversation memory: `local-storage/conversations.sqlite` (checkpointer, key `thread_id`)
- user memory: `local-storage/user_memory.sqlite` (store, namespace `("users", user_id)`)
- delete both: `python -m helpdesk.cli reset`

### Step 5 — Tests (no key, no internet)

```bash
python -m pytest -v
```

30 tests (some are parametrised). They use `helpdesk/fake_model.py` instead of a real model:
keyword rules that return the same message types (`tool_calls` or text), so every run gives the same result.
They check the **graph, tools and storage**, not how clever a model is.

### Step 6 — CI

`.github/workflows/tests.yml` runs `pytest` on every push, on Ubuntu and Windows, Python 3.13.

### What each test protects against

| Part | Test | Mistake it would catch |
| --- | --- | --- |
| 1 | `test_original_graph_routes`, `test_changed_graph_routes` | wrong rule order, case sensitivity, `wi-fi` not matched, missing clarify branch |
| 1 | `test_state_after_each_node` | a node overwriting `message`, `reply` set too early |
| 2 | `test_status_depends_on_snapshot`, `test_password_topic_maps_to_account_recovery` | ignoring the snapshot, `unknown` treated as working, wrong service for passwords |
| 2 | `test_prepare_ticket_*` | missing template fields, a ticket with invented/empty steps, a password inside a ticket |
| 2 | `test_operational_leads_to_ticket`, `test_outage_leads_to_no_ticket`, `test_unknown_status_asks_user` | the loop not returning to the model, a hard-coded snapshot |
| 2 | `test_ticket_records_checked_status_from_program` | the model (not the tool result) deciding the ticket's status or user |
| 2 | `test_loop_limit_stops_endless_tool_requests` | an endless model ↔ tools loop |
| 3 | `test_conversation_survives_process_restart` | an in-memory checkpointer: state lost when the process ends |
| 3 | `test_preference_survives_restart_in_new_thread` | the preference saved in the thread instead of user memory |
| 3 | `test_users_are_separated`, `test_threads_are_separated` | memory leaking between users or conversations |

The memory tests start the CLI as a **new Python process** (`subprocess`) for each message, so "restart"
is a real restart, not just a new object in the same process.

The real-model runs (S06–S14) are done by hand with the command in Step 3 and are not part of CI,
because they need an API key and the model's answers are not exactly the same every time.

---

## Choices and limitations

**Storage.** SQLite for both memories: one file each, no server, survives restarts, works on
Windows, and LangGraph provides `SqliteSaver` and `SqliteStore`. Two separate files make the two
kinds of memory visible. Files are under `local-storage/` (git-ignored).

**Model adapter.** `langchain-openai`'s `ChatOpenAI` with an optional `OPENAI_BASE_URL`, so the
same code works with OpenAI or any OpenAI-compatible provider (I used Groq, `openai/gpt-oss-120b`).

**Own `tools_node`** instead of the prebuilt `ToolNode`: so the program can add `user_id`,
`thread_id`, `status_profile` and the store, which the model must not choose, and so the place
where tools are executed is visible in my code.

**Limitations.**
- Saving the preference depends on the model calling `remember_preference`; a model could miss it.
- Whether the model obeys "only if operating" depends on the model; the code only guarantees that
  the ticket's `service_status` comes from a real tool result.
- Conversation memory grows without limit (no trimming or summarising, cf. HW2).
- The secret check in tickets is a simple regular expression.
- Reply quality in Kazakh depends on the model.
- In the real run the model sometimes sends extra arguments (S09: `"wifi": "wifi"` in `prepare_ticket`); `tools_node` reads only the known fields, so they are ignored.
- Answers of the real model are not identical between runs, so S06–S14 logs show one run, not a fixed result.

---

## Supplied scenarios — my actual results

All commands are run from the repository root. Each Part 2–3 scenario resets
`local-storage/scenarios/` first; `restart_process` starts a new Python process.

| Scenario | Command or manual steps | Log file | What happened / what I changed |
| --- | --- | --- | --- |
| S01 — Simple Wi-Fi route | `python -m helpdesk.run_scenarios S01` | [S01](outputs/S01.md) | `read_request → wifi_help`; reply = GUIDE-WIFI steps. As predicted. |
| S02 — Case-insensitive password route | `python -m helpdesk.run_scenarios S02` | [S02](outputs/S02.md) | `read_request → password_help`; `PASSWORD` matched after `lower()`. |
| S03 — Unsupported request | `python -m helpdesk.run_scenarios S03` | [S03](outputs/S03.md) | `read_request → other_help`; asks Wi-Fi or password. |
| S04 — Two topics before the graph change | `python -m helpdesk.run_scenarios S04` | [S04](outputs/S04.md) | original graph: `topics_found=["wifi","password"]` but rule 1 wins → `wifi_help`; password part ignored. |
| S05 — Two topics after adding clarification | `python -m helpdesk.run_scenarios S05` | [S05](outputs/S05.md) | changed graph: `read_request → clarify_problem`; asks which problem first. |
| S06 — Instructions then local ticket | `python -m helpdesk.run_scenarios S06` | [S06](outputs/S06.md) | `check_service_status` → `operational` → `prepare_ticket`; draft `DRAFT-20261109-165904-300E.json` written; status in the ticket came from the tool result. |
| S07 — The same request during a Wi-Fi outage | `python -m helpdesk.run_scenarios S07` | [S07](outputs/S07.md) | snapshot `wifi_outage`: status `outage` → **no ticket**; the model says Wi-Fi is down. |
| S08 — Status source unavailable | `python -m helpdesk.run_scenarios S08` | [S08](outputs/S08.md) | snapshot `status_unavailable`: status `unknown` → no ticket; the model says it cannot confirm and asks the user. |
| S09 — Missing ticket details | `python -m helpdesk.run_scenarios S09` | [S09](outputs/S09.md) | "Prepare a support ticket." → no tool call, the model asks for the problem and steps; after the user gives them: status check → ticket `DRAFT-…-C4E4`. |
| S10 — Use the current conversation | `python -m helpdesk.run_scenarios S10` | [S10](outputs/S10.md) | 2nd message: 4 earlier messages loaded; the steps are recalled from the conversation, no tool used. |
| S11 — Persist and recall after restart | `python -m helpdesk.run_scenarios S11` | [S11](outputs/S11.md) | 1st message saves Kazakh (`remember_preference`) and makes a ticket; 2nd message in a **new process** reloads 8 messages and answers in Kazakh. |
| S12 — Preference across threads without replay | `python -m helpdesk.run_scenarios S12` | [S12](outputs/S12.md) | new thread, 0 earlier messages, but user memory → `reply_language=Kazakh`; answer in Kazakh. |
| S13 — Do not share memory between users | `python -m helpdesk.run_scenarios S13` | [S13](outputs/S13.md) | user B reads its own namespace → nothing saved; answer: no preference, no earlier problem. |
| S14 — Password recovery outage | `python -m helpdesk.run_scenarios S14` | [S14](outputs/S14.md) | snapshot `recovery_outage`: `check_service_status(account_recovery)` → `outage`; no ticket, reports the known problem. |

---

## AI tool disclosure

The code, tests and first drafts of the explanations were written with Claude (Anthropic).
I ran the program, the tests and the real-model scenarios myself, checked the logs and edited the
answers to match my own runs.
