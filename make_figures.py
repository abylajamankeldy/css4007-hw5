"""Draw the pictures used in SUBMISSION.md (run: python make_figures.py -> figures/*.png).

All numbers and names come from outputs/S01-S14.md and the code; nothing is computed by a model here.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({"font.size": 10.5, "font.family": "DejaVu Sans"})
OUT = "figures/"
C = {"node": "#EEF3FC", "model": "#FFF1DC", "code": "#E3F4E8", "end": "#EEEEEE", "warn": "#FBE0E0",
     "blue": "#2F6FE0", "orange": "#E8730C", "green": "#1F9D55", "red": "#C93C3C"}


def box(ax, x, y, w, h, text, fc, ec="#333", fs=10, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else None, wrap=True)


def arrow(ax, a, b, text="", col="#333", ls="-", rad=0.0, fs=9):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, lw=1.6, color=col, ls=ls,
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + 0.12, text, ha="center", fontsize=fs, color=col)


def canvas(w, h, title):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off")
    ax.set_title(title, fontsize=12.5, fontweight="bold")
    return fig, ax


# 1 — Part 1: messages -> route (S01-S05)
fig, ax = canvas(12, 5.2, "Part 1: rules choose the route (no model)")
rows = [("S01", '"I cannot connect to Wi-Fi."', "wifi", "wifi_help", C["code"]),
        ("S02", '"I forgot my PASSWORD."', "password", "password_help", C["code"]),
        ("S03", '"My laptop screen is broken."', "—", "other_help", C["end"]),
        ("S04", '"My Wi-Fi password does not work."\n(original graph)', "wifi, password", "wifi_help\n(password ignored!)", C["warn"]),
        ("S05", "same message\n(changed graph)", "wifi, password", "clarify_problem\n(asks which first)", C["code"])]
heads = ["scenario", "message", "read_request:\ntopics_found", "router → node"]
xs = [0.2, 1.3, 5.6, 8.4]; ws = [0.9, 4.1, 2.6, 3.4]
for x, w, t in zip(xs, ws, heads):
    ax.text(x + w / 2, 4.55, t, ha="center", fontweight="bold", fontsize=10)
for i, (s, msg, top, node, fc) in enumerate(rows):
    y = 3.75 - i * 0.85
    box(ax, xs[0], y, ws[0], 0.68, s, "#FFFFFF", bold=True)
    box(ax, xs[1], y, ws[1], 0.68, msg, "#FFFFFF", fs=9.5)
    box(ax, xs[2], y, ws[2], 0.68, top, C["node"], fs=9.5)
    box(ax, xs[3], y, ws[3], 0.68, node, fc, fs=9.5)
    arrow(ax, (xs[1] + ws[1], y + .34), (xs[2], y + .34)); arrow(ax, (xs[2] + ws[2], y + .34), (xs[3], y + .34))
ax.text(0.2, 0.15, "Rule order: wifi first, then password, else other. The change (S05): if two topics are found → clarify_problem first.",
        fontsize=9.5, color="#444")
fig.tight_layout(); fig.savefig(OUT + "fig1_part1_routes.png", dpi=150); plt.close(fig)

# 2 — Part 2: the loop, with the real S06 trace
fig, ax = canvas(12, 5.6, "Part 2: the model REQUESTS a tool, my code EXECUTES it (S06, 2nd message)")
box(ax, 0.2, 2.4, 1.3, 0.8, "START", C["end"], bold=True)
box(ax, 2.0, 2.4, 1.9, 0.8, "load_memory", C["node"], bold=True)
box(ax, 4.5, 2.4, 2.0, 0.8, "agent\n(model)", C["model"], bold=True)
box(ax, 4.5, 0.4, 2.0, 0.8, "tools\n(my code)", C["code"], bold=True)
box(ax, 8.2, 3.9, 1.9, 0.8, "END", C["end"], bold=True)
box(ax, 8.2, 2.4, 1.9, 0.8, "loop_limit", C["warn"], bold=True)
arrow(ax, (1.5, 2.8), (2.0, 2.8)); arrow(ax, (3.9, 2.8), (4.5, 2.8))
arrow(ax, (5.2, 2.4), (5.2, 1.2), "tool_calls", C["orange"], fs=9)
arrow(ax, (5.8, 1.2), (5.8, 2.4), "results", C["green"], fs=9)
arrow(ax, (6.5, 3.0), (8.2, 4.2), "text answer", C["blue"])
arrow(ax, (6.5, 2.7), (8.2, 2.75), "tool_rounds ≥ 4", C["red"])
trace = ["1 load_memory: 4 earlier messages of thread s06",
         "2 agent → requests check_service_status(wifi)",
         "3 tools → status = operational (snapshot normal)",
         "4 agent → requests prepare_ticket(summary, steps)",
         "5 tools → adds user_id, thread_id, status; writes ticket",
         "6 agent → text answer → END   (2 tool rounds)"]
for i, t in enumerate(trace):
    ax.text(7.0, 1.9 - i * 0.34, t, fontsize=8.6, family="DejaVu Sans Mono", va="top")
ax.text(0.2, 4.9, "Model chooses: which tool, service, summary, steps.\nProgram adds: user_id, thread_id, status_profile, store.",
        fontsize=9.5, color="#444")
fig.tight_layout(); fig.savefig(OUT + "fig2_agent_loop.png", dpi=150); plt.close(fig)

# 3 — same request, three snapshots
fig, ax = canvas(12, 4.2, "Same message, three status snapshots (chosen by the program, not by the model)")
box(ax, 0.2, 1.5, 3.0, 1.2, '"I enabled Wi-Fi and forgot the network…\nCheck whether Wi-Fi is down.\nIf operating, prepare a ticket."', "#FFFFFF", fs=8.8)
for i, (sc, snap, st, out, fc) in enumerate([("S06", "normal", "operational", "ticket created", C["code"]),
                                             ("S07", "wifi_outage", "outage", "no ticket", C["warn"]),
                                             ("S08", "status_unavailable", "unknown", "no ticket,\nasks the user", C["model"])]):
    y = 2.9 - i * 1.25
    box(ax, 4.0, y, 2.4, 0.8, f"{sc}\nsnapshot: {snap}", C["node"], fs=9)
    box(ax, 7.0, y, 2.0, 0.8, f"status =\n{st}", "#FFFFFF", fs=9.5)
    box(ax, 9.6, y, 2.2, 0.8, out, fc, fs=9.5, bold=True)
    arrow(ax, (3.2, 2.1), (4.0, y + .4)); arrow(ax, (6.4, y + .4), (7.0, y + .4)); arrow(ax, (9.0, y + .4), (9.6, y + .4))
ax.text(0.2, 0.15, "unknown ≠ operational: the bot does not create a ticket when it cannot confirm the service is up.", fontsize=9.5, color="#444")
fig.tight_layout(); fig.savefig(OUT + "fig3_snapshots.png", dpi=150); plt.close(fig)

# 4 — two memories
fig, ax = canvas(12, 5.4, "Part 3: two memories, two SQLite files")
box(ax, 0.2, 2.2, 5.3, 2.3, "", C["node"])
ax.text(2.85, 4.2, "conversation memory", ha="center", fontweight="bold")
ax.text(2.85, 3.85, "local-storage/conversations.sqlite\ncheckpointer SqliteSaver · key = thread_id", ha="center", fontsize=9, va="top")
for i, t in enumerate(["thread s10: 4 messages → S10 recalls the steps",
                       "thread restart-a: 8 messages → S11 after restart",
                       "thread preference-a2: 0 messages (new chat)"]):
    ax.text(0.45, 3.05 - i * 0.32, "• " + t, fontsize=9)
box(ax, 6.5, 2.2, 5.3, 2.3, "", C["code"])
ax.text(9.15, 4.2, "user memory", ha="center", fontweight="bold")
ax.text(9.15, 3.85, "local-storage/user_memory.sqlite\nstore SqliteStore · key = ('users', user_id)", ha="center", fontsize=9, va="top")
for i, t in enumerate(["('users', 'demo-user-a') → reply_language = Kazakh",
                       "('users', 'demo-user-b') → nothing saved",
                       "written only by remember_preference"]):
    ax.text(6.75, 3.05 - i * 0.32, "• " + t, fontsize=9)
res = [("S10", "same thread", "remembers steps", C["node"]), ("S11", "new process, same thread", "remembers all, Kazakh", C["node"]),
       ("S12", "same user, new thread", "Kazakh from user memory", C["code"]), ("S13", "other user", "nothing shared", C["code"])]
for i, (s, how, what, fc) in enumerate(res):
    x = 0.2 + i * 2.95
    box(ax, x, 0.35, 2.75, 1.25, f"{s}\n{how}\n→ {what}", fc, fs=9)
fig.tight_layout(); fig.savefig(OUT + "fig4_memory.png", dpi=150); plt.close(fig)

# 5 — tests
fig, ax = canvas(12, 3.6, "Part 4: 30 tests with a fake model (no key, same result every run) + CI on Ubuntu and Windows")
parts = [("Part 1\ntest_routing.py", "routes, rule order,\nstate after each node", C["node"]),
         ("Part 2\ntest_tools.py", "statuses, ticket fields,\nmissing steps, secrets", C["code"]),
         ("Part 2\ntest_agent_loop.py", "ticket / no ticket / ask,\nstatus from program, loop limit", C["model"]),
         ("Part 3\ntest_memory.py", "restart (new process),\nusers and threads separated", C["code"])]
for i, (h, t, fc) in enumerate(parts):
    x = 0.2 + i * 2.95
    box(ax, x, 1.55, 2.75, 0.95, h, fc, bold=True, fs=9.5)
    ax.text(x + 1.375, 1.35, t, ha="center", va="top", fontsize=9)
box(ax, 3.5, 0.05, 5.0, 0.5, "push → GitHub Actions → python -m pytest -v", C["end"], fs=9.5)
fig.tight_layout(); fig.savefig(OUT + "fig5_tests.png", dpi=150); plt.close(fig)
print("ok")
