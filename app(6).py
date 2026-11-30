"""
Evacuation Planner - Streamlit web application
Uses the functions from evacuation_complete.py (keep both files in the same folder).

Run locally:  pip install -r requirements.txt
              streamlit run app.py
"""
import os
import tempfile
import time

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from matplotlib import animation, colors

import evacuation_complete as ev

st.set_page_config(page_title="Evacuation Planner", page_icon="🚪", layout="wide")


# ------------------------------------------------------------------ computation
def compute(people, num_exits, num_groups, capacity, scenario):
    """Run the whole evacuation and every comparison. Returns a dict of results."""
    num_groups = min(num_groups, people)
    sizes = [people // num_groups + (1 if i < people % num_groups else 0)
             for i in range(num_groups)]
    G, exits = ev.build_building(num_exits)
    fire_start = (6, 12)
    starts = ev.place_groups(G, exits, num_groups, fire_start)
    quake = ev.make_quake_events(G, exits, starts)

    # one strategy only: groups choose exits by path cost + expected waiting time at the exit
    strategy = "Balanced exits"
    result, frames = ev.simulate(G, exits, starts, sizes, capacity, scenario, True,
                                 fire_start, quake, record=True)

    last = f"the last group is out at step {result['last_out']}" if result["last_out"] is not None \
        else "nobody got out"
    best_note = f"{result['out']} / {people} people evacuated, {last}."

    # comparison: search algorithms, 6 steps after the disaster started
    hazard = ev.hazard_at(scenario, 6, G, fire_start, quake)
    stats = {a: {"extra": [], "optimal": 0, "nodes": [], "ms": []} for a in ev.ALGORITHMS}
    used = 0
    for s in starts:
        ref, _ = ev.search(G, s, exits, hazard, "Dijkstra")
        if ref is None:
            continue
        used += 1
        ref_cost = ev.path_cost(ref, hazard)
        for algo in ev.ALGORITHMS:
            t0 = time.perf_counter()
            path, expanded = ev.search(G, s, exits, hazard, algo)
            ms = (time.perf_counter() - t0) * 1000
            cost = ev.path_cost(path, hazard)
            stats[algo]["extra"].append(cost - ref_cost)
            stats[algo]["optimal"] += cost == ref_cost
            stats[algo]["nodes"].append(expanded)
            stats[algo]["ms"].append(ms)
    algo_rows = []
    for algo in ev.ALGORITHMS if used else []:
        s = stats[algo]
        algo_rows.append({"Algorithm": algo,
                          "Avg extra cost": round(sum(s["extra"]) / used, 2),
                          "Optimal paths": f"{s['optimal']} / {used}",
                          "Avg cells examined": round(sum(s["nodes"]) / used, 1),
                          "Avg time (ms)": round(sum(s["ms"]) / used, 3)})

    return {"people": people, "sizes": sizes, "G": G, "exits": exits, "starts": starts,
            "fire_start": fire_start, "scenario": scenario, "strategy": strategy,
            "result": result, "frames": frames[:150], "best_note": best_note,
            "algo_rows": algo_rows, "used": used}


# ------------------------------------------------------------------ drawing
def draw_frame(run, i):
    """One time step of the evacuation as a picture."""
    G, exits, scenario = run["G"], run["exits"], run["scenario"]
    f = run["frames"][i]
    base = [[1 if (r, c) not in G else 2 if (r, c) in exits else 0 for c in range(ev.COLS)]
            for r in range(ev.ROWS)]
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.imshow(base, cmap=colors.ListedColormap(["#f1f3f5", "#343a40", "#51cf66"]), vmin=0, vmax=2)
    ax.set_xticks([])
    ax.set_yticks([])
    for (r, c) in f["hazard"]:
        if base[r][c] != 1:
            ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1,
                                       color=ev.HAZARD_COLOR[scenario], alpha=0.75))
    shared = {}
    for k, g in enumerate(f["groups"]):
        if g["status"] in ("moving", "waiting"):
            shared.setdefault(g["pos"], []).append(k)
    for k, g in enumerate(f["groups"]):
        col = ev.GROUP_COLORS[k % len(ev.GROUP_COLORS)]
        if g["status"] == "escaped":
            continue
        if g["status"] == "trapped":
            ax.plot(g["pos"][1], g["pos"][0], "x", color="red", markersize=16, mew=4)
            continue
        if len(g["path"]) > 1:
            ax.plot([p[1] for p in g["path"]], [p[0] for p in g["path"]], "-", color=col, alpha=0.35, lw=2)
        mates = shared[g["pos"]]
        x = g["pos"][1] + (mates.index(k) - (len(mates) - 1) / 2) * 0.5
        ax.plot(x, g["pos"][0], "o", color=col, markersize=20 if len(mates) == 1 else 14,
                markeredgecolor="white", mew=2)
        ax.text(x, g["pos"][0], str(g["remaining"]), color="white", ha="center", va="center",
                fontsize=8, fontweight="bold")
    out = sum(run["sizes"]) - sum(g["remaining"] for g in f["groups"])
    ax.set_title(f"{scenario} | step {f['t']} | evacuated {out}/{sum(run['sizes'])}", fontsize=12)
    return fig


def plan_rows(run):
    """For every group: which exit, when it gets there, how long it waits there, when it is out."""
    exits, frames, rows = run["exits"], run["frames"], []
    for k, g in enumerate(frames[0]["groups"]):
        path = g["path"]
        planned = exits.index(path[-1]) + 1 if path else None
        last = frames[-1]["groups"][k]
        arrive = next((f["t"] for f in frames
                       if f["groups"][k]["status"] != "trapped" and f["groups"][k]["pos"] in exits), None)
        out_step = next((f["t"] for f in frames if f["groups"][k]["status"] == "escaped"), None)
        first_out = next((f["t"] for f in frames if f["groups"][k]["remaining"] < run["sizes"][k]), None)
        used = exits.index(last["pos"]) + 1 if last["status"] == "escaped" else None
        rows.append({"group": k + 1, "people": run["sizes"][k], "planned": planned, "used": used,
                     "arrive": arrive, "out": out_step,
                     # total time at the exit: from arriving until the whole group is out
                     "wait": out_step - arrive if (arrive is not None and out_step is not None) else None,
                     # time in the queue: from arriving until the first person is let out
                     "queue": first_out - arrive if (arrive is not None and first_out is not None) else None,
                     "status": last["status"]})
    return rows


def plan_sentences(rows):
    """One line per group: exit, time to reach it, waiting time there."""
    lines = []
    for p in rows:
        exit_no = p["used"] or p["planned"]
        if p["status"] == "trapped" or exit_no is None:
            lines.append(f"- **Group {p['group']}** ({p['people']} people): no safe route to an exit - trapped.")
            continue
        text = f"- **Group {p['group']}** ({p['people']} people) should go to **Exit {exit_no}**."
        if p["arrive"] is not None:
            text += f" Time to reach the exit: **{p['arrive']} step{'s' if p['arrive'] != 1 else ''}**."
        if p["wait"] is not None:
            text += (f" Waiting at the exit: **{p['wait']} step{'s' if p['wait'] != 1 else ''}**"
                     f" (out at step {p['out']}).")
        else:
            text += " Not out within the first 150 steps."
        if p["used"] and p["planned"] and p["used"] != p["planned"]:
            text += f" The first route (Exit {p['planned']}) was blocked, so this group used Exit {p['used']}."
        lines.append(text)
    return "\n".join(lines)


def exit_wait_sentences(rows, exits):
    """One line per exit: which groups use it and how long people wait there."""
    lines = []
    for e in range(1, len(exits) + 1):
        users = [p for p in rows if (p["used"] or p["planned"]) == e]
        if not users:
            lines.append(f"- **Exit {e}**: not used, nobody waits here.")
            continue
        names = ", ".join(f"Group {p['group']}" for p in users)
        waits = [p["wait"] for p in users if p["wait"] is not None]
        text = f"- **Exit {e}** ({names}, {sum(p['people'] for p in users)} people)."
        if waits:
            text += (f" Longest wait: **{max(waits)} step{'s' if max(waits) != 1 else ''}**, "
                     f"average wait: {sum(waits) / len(waits):.1f} steps.")
        lines.append(text)
    return "\n".join(lines)


def draw_routes(run):
    """Picture of the first route planned for every group (before the danger blocks anything)."""
    G, exits, scenario = run["G"], run["exits"], run["scenario"]
    groups = run["frames"][0]["groups"]
    base = [[1 if (r, c) not in G else 2 if (r, c) in exits else 0 for c in range(ev.COLS)]
            for r in range(ev.ROWS)]
    fig, ax = plt.subplots(figsize=(11, 5.8))
    ax.imshow(base, cmap=colors.ListedColormap(["#f1f3f5", "#343a40", "#51cf66"]), vmin=0, vmax=2)
    for (r, c) in run["frames"][0]["hazard"]:
        ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, color=ev.HAZARD_COLOR[scenario], alpha=0.75))
    n = len(groups)
    for k, g in enumerate(groups):
        path, col = g["path"], ev.GROUP_COLORS[k % len(ev.GROUP_COLORS)]
        if len(path) < 2:
            continue
        off = (k - (n - 1) / 2) * 0.09          # small shift so shared corridors stay readable
        ax.plot([p[1] + off for p in path], [p[0] + off for p in path], "-", color=col, lw=3, alpha=0.9)
        ax.plot(path[0][1] + off, path[0][0] + off, "o", color=col, markersize=15,
                markeredgecolor="white", mew=2)
        ax.text(path[0][1] + off, path[0][0] + off, str(k + 1), color="white", ha="center",
                va="center", fontsize=8, fontweight="bold")
        ax.annotate("", xy=(path[-1][1] + off, path[-1][0] + off),
                    xytext=(path[-2][1] + off, path[-2][0] + off),
                    arrowprops=dict(arrowstyle="-|>", color=col, lw=3))
    for i, (r, c) in enumerate(exits, start=1):
        ax.text(c, r - 0.95 if r == 0 else r + 0.95, f"Exit {i}", ha="center", va="center",
                fontsize=10, fontweight="bold", color="#2f9e44")
    ax.set_ylim(ev.ROWS - 0.5 + 1.3, -0.5 - 1.3)
    ax.axis("off")
    fig.tight_layout()
    return fig


def make_gif(run):
    """Animated GIF of the whole evacuation, returned as bytes."""
    fig, anim = ev.make_animation(run["G"], run["exits"], run["frames"], run["sizes"],
                                  run["scenario"], run["strategy"])
    path = os.path.join(tempfile.gettempdir(), "evacuation_streamlit.gif")
    anim.save(path, writer=animation.PillowWriter(fps=2))
    plt.close(fig)
    with open(path, "rb") as fh:
        return fh.read()


# ------------------------------------------------------------------ pages (step by step)
STEPS = ["Welcome", "People", "Building", "Disaster", "Review", "Results"]
DEFAULTS = {"people": 120, "groups": 5, "exits": 3, "capacity": 10, "scenario": "Fire"}
DISASTERS = {"Fire": "Starts in the middle of the building and spreads to the next squares every 3 steps.",
             "Flood": "Water rises from the bottom, one row every 3 steps, so the lower exits close first.",
             "Earthquake": "Debris suddenly blocks some squares at steps 2, 4 and 6."}

st.session_state.setdefault("page", 0)
cfg = st.session_state.setdefault("cfg", dict(DEFAULTS))
page = st.session_state["page"]


def go(n):
    st.session_state["page"] = n


def run_now():
    st.session_state["page"] = 5
    st.session_state["need_run"] = True


def restart():
    st.session_state["cfg"] = dict(DEFAULTS)
    st.session_state["page"] = 0
    st.session_state.pop("run", None)


def nav(back, nxt, label="Next"):
    c1, c2, _ = st.columns([1, 1, 4])
    if back is not None:
        c1.button("← Back", on_click=go, args=(back,), key=f"back{page}")
    if nxt is not None:
        c2.button(f"{label} →", type="primary", on_click=go, args=(nxt,), key=f"next{page}")


# ---- header and sidebar
st.title("🚪 Evacuation Planner")
with st.sidebar:
    st.header("Steps")
    for i, name in enumerate(STEPS):
        st.markdown(("**👉 " + name + "**") if i == page else (("✅ " if i < page else "⚪ ") + name))
    st.divider()
    st.caption("A* route planning with exit capacity, spreading hazards and dynamic re-planning.")
    st.caption("App version 8")
if 0 < page < 5:
    st.progress(page / 4, text=f"Step {page} of 4")

# ---- 0. Welcome
if page == 0:
    st.header("Welcome")
    with st.container(border=True):
        st.write("This application plans how to evacuate a building during a **fire, flood or earthquake**.")
        st.write("You answer a few simple questions. The program then finds the **best exit and the best "
                 "route for every group** of people with the **A\\* search algorithm**, and writes the plan "
                 "for you. If a route gets blocked, the group plans a new one.")
        st.markdown("1. How many people are in the building?\n2. How many exits does it have?\n"
                    "3. Which disaster happens?")
    st.button("Start →", type="primary", on_click=go, args=(1,))

# ---- 1. People
elif page == 1:
    st.header("How many people are in the building?")
    with st.container(border=True):
        cfg["people"] = st.number_input("Number of people", 1, 2000, int(cfg["people"]), step=10)
        cfg["groups"] = st.slider("Split them into how many groups?", 1, 9, int(cfg["groups"]))
        st.caption("People move in groups. Each group follows one route at a time.")
    nav(0, 2)

# ---- 2. Building
elif page == 2:
    st.header("How many exits does the building have?")
    with st.container(border=True):
        cfg["exits"] = st.slider("Number of exits", 1, 6, int(cfg["exits"]))
        cfg["capacity"] = st.number_input("People one exit can let out per step", 1, 200, int(cfg["capacity"]))
    nav(1, 3)

# ---- 3. Disaster
elif page == 3:
    st.header("Which disaster happens?")
    with st.container(border=True):
        cfg["scenario"] = st.radio("Disaster", list(DISASTERS), index=list(DISASTERS).index(cfg["scenario"]))
        st.info(DISASTERS[cfg["scenario"]])
    nav(2, 4)

# ---- 4. Review
elif page == 4:
    st.header("Review your answers")
    with st.container(border=True):
        st.dataframe(pd.DataFrame({
            "Question": ["People", "Groups", "Exits", "People per exit per step", "Disaster"],
            "Your answer": [str(x) for x in (cfg["people"], cfg["groups"], cfg["exits"], cfg["capacity"],
                                             cfg["scenario"])]}), hide_index=True, width="stretch")
        st.caption("The application will choose an exit for every group, taking the waiting time at each exit into account.")
    c1, c2, _ = st.columns([1, 1, 4])
    c1.button("← Back", on_click=go, args=(3,), key="back4")
    c2.button("Find the best plan", type="primary", on_click=run_now, key="run4")

# ---- 5. Results
else:
    if st.session_state.pop("need_run", False) or "run" not in st.session_state:
        with st.spinner("Planning the evacuation..."):
            st.session_state["run"] = compute(int(cfg["people"]), int(cfg["exits"]), int(cfg["groups"]),
                                              int(cfg["capacity"]), cfg["scenario"])
            st.session_state["gif"] = make_gif(st.session_state["run"])
            st.session_state["step"] = 0
    run = st.session_state["run"]
    res = run["result"]

    st.header("Results")
    st.caption(f"{run['scenario']} | {run['people']} people in groups {run['sizes']}")
    st.success(run["best_note"])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("People evacuated", f"{res['out']} / {run['people']}")
    c2.metric("Last group out (steps)", res["last_out"] if res["last_out"] is not None else "-")
    c3.metric("Groups trapped", res["trapped"])
    c4.metric("A* cells examined", res["nodes"])

    tab_routes, tab_gif, tab_step, tab_cmp = st.tabs(["Evacuation plan", "Animation", "Step by step", "Comparisons"])
    with tab_routes:
        rows = plan_rows(run)
        st.subheader("Which group should go to which exit")
        st.markdown(plan_sentences(rows))
        st.subheader("Waiting time at each exit")
        st.markdown(exit_wait_sentences(rows, run["exits"]))
        st.caption("Time to reach the exit = steps the group walks. Waiting at the exit = steps from "
                   "arriving until the whole group is out, because an exit lets only "
                   f"{cfg['capacity']} people out per step. If the danger blocks a route, the group "
                   "plans a new one (watch it in the Animation tab).")
        fig = draw_routes(run)
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Each coloured line is the route planned for one group, and the arrow points to its exit.")
    with tab_gif:
        st.image(st.session_state["gif"], width="stretch")
        st.caption("Circles are groups (number = people still inside). Thin lines are planned routes. Red X = trapped.")
    with tab_step:
        step = st.slider("Time step", 0, len(run["frames"]) - 1, key="step")
        fig = draw_frame(run, step)
        st.pyplot(fig)
        plt.close(fig)
    with tab_cmp:
        st.subheader("Search algorithms")
        if run["algo_rows"]:
            st.dataframe(pd.DataFrame(run["algo_rows"]), hide_index=True, width="stretch")
            st.caption(f"{run['used']} groups, {run['scenario'].lower()} after 6 steps. "
                       "Extra cost 0 = best possible path; fewer cells examined = less searching.")
        else:
            st.info("No group had a route at that time, so there is nothing to compare.")

    b1, b2, _ = st.columns([1, 1, 4])
    b1.button("Change answers", on_click=go, args=(1,), key="change6")
    b2.button("Start again", on_click=restart, key="restart6")
