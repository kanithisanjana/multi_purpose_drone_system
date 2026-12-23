"""Level 2 Drone Fleet Mission Simulator.  Run:  python -m streamlit run app.py"""
import heapq, math, time
from functools import lru_cache
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from ortools.sat.python import cp_model

GRID, CELL, SERVICE = 40, 0.25, 1.0   # cells, km per cell, inspection minutes
SENSORS = ["Camera", "Thermal", "Multispectral"]
WEIGHT = {"Critical": 8, "High": 4, "Medium": 2, "Low": 1}
COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#e377c2", "#8c564b"]

RTB = True

def home_km(pos, d, blocked):
    r = astar(pos, d["home"], blocked) if RTB else None
    return r[1] if r else (math.inf if RTB else 0)

@lru_cache(maxsize=20000)
def astar(start, goal, blocked):
    def h(c):
        dx, dy = abs(c[0]-goal[0]), abs(c[1]-goal[1])
        return max(dx, dy) + 0.414 * min(dx, dy)
    if goal in blocked:
        return None
    q, cost, parent = [(h(start), start)], {start: 0.0}, {}
    while q:
        _, c = heapq.heappop(q)
        if c == goal:
            path = [c]
            while c in parent:
                c = parent[c]
                path.append(c)
            return tuple(path[::-1]), cost[goal] * CELL
        x, y = c
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                n = (x+dx, y+dy)
                if not (dx or dy) or n in blocked or not (0 <= n[0] < GRID and 0 <= n[1] < GRID):
                    continue
                if dx and dy and ((x+dx, y) in blocked or (x, y+dy) in blocked):
                    continue
                new = cost[c] + math.hypot(dx, dy)
                if new < cost.get(n, math.inf):
                    cost[n], parent[n] = new, c
                    heapq.heappush(q, (new + h(n), n))

def cells(zones):
    out = set()
    for r in zones.dropna().itertuples(index=False):
        x1, x2 = sorted([int(r.x1), int(r.x2)])
        y1, y2 = sorted([int(r.y1), int(r.y2)])
        out |= {(x, y) for x in range(max(x1, 0), min(x2, GRID-1)+1) for y in range(max(y1, 0), min(y2, GRID-1)+1)}
    return frozenset(out)

def clean(df, kind, blocked):
    good, seen = [], set()
    for r in df.to_dict("records"):
        if any(pd.isna(v) or str(v).strip() == "" for v in r.values()):
            st.warning(f"{kind}: a row with empty values was skipped.")
            continue
        p = (int(r["x"]), int(r["y"]))
        bad = r["id"] in seen or not all(0 <= v < GRID for v in p) or p in blocked
        if kind == "Drone":
            bad = bad or r["speed"] <= 0 or r["max_range"] <= 0 or not 0 <= r["battery"] <= 100
        if bad:
            st.warning(f"{kind} {r['id']} skipped: duplicate ID, invalid value, off the map or in a no-fly zone.")
            continue
        seen.add(r["id"])
        good.append({**r, "pos": p})
    return good

def greedy(state, tasks, blocked):
    """Baseline: always take the shortest feasible next leg; ignores priority."""
    orders, at, left = {d["id"]: [] for d in state}, {d["id"]: (d["pos"], d["free"]) for d in state}, list(tasks)
    while left:
        options = []
        for d in state:
            pos, free = at[d["id"]]
            for t in left:
                r = astar(pos, t["pos"], blocked)
                if t["sensor"] == d["sensor"] and r and r[1] + home_km(t["pos"], d, blocked) <= free:
                    options.append((r[1], d["id"], t["id"], t))
        if not options:
            break
        km, did, _, t = min(options, key=lambda o: o[:3])
        orders[did].append(t)
        at[did] = (t["pos"], at[did][1] - km)
        left.remove(t)
    return orders

def optimise(state, tasks, blocked, w_time, w_energy):
    """CP-SAT: one route per drone; priority coverage first, then response, time, energy."""
    m = cp_model.CpModel()
    horizon = 100000
    makespan = m.NewIntVar(0, horizon, "span")
    arrivals = {}
    visits, arcs_used, cost = {j: [] for j in range(len(tasks))}, [], []
    for i, d in enumerate(state):
        nodes = [j for j, t in enumerate(tasks) if t["sensor"] == d["sensor"]]
        if not nodes:
            continue
        arrive = {j: m.NewIntVar(0, horizon, f"a{i}_{j}") for j in nodes}
        arcs, dist = [], []
        arrivals.update({(i, j): v for j, v in arrive.items()})
        idle = m.NewBoolVar(f"idle{i}")
        arcs.append((0, 0, idle))
        for j in nodes:
            used = m.NewBoolVar(f"v{i}_{j}")
            visits[j].append(used)
            arcs.append((j+1, j+1, used.Not()))
            back = m.NewBoolVar(f"end{i}_{j}")
            arcs.append((j+1, 0, back))
            h = home_km(tasks[j]["pos"], d, blocked)
            if h == math.inf:
                m.Add(back == 0)
            else:
                dist.append(int(h * 1000) * back)
            m.Add(makespan >= arrive[j]).OnlyEnforceIf(used)
            for k in [None] + [k for k in nodes if k != j]:
                r = astar(d["pos"] if k is None else tasks[k]["pos"], tasks[j]["pos"], blocked)
                if not r:
                    continue
                arc = m.NewBoolVar(f"x{i}_{k}_{j}")
                arcs.append((0 if k is None else k+1, j+1, arc))
                secs = int((r[1] / d["speed"] * 60 + SERVICE) * 60)
                before = int(d["t0"] * 60) if k is None else arrive[k]
                m.Add(arrive[j] >= before + secs).OnlyEnforceIf(arc)
                dist.append(int(r[1] * 1000) * arc)
            cost.append(WEIGHT[tasks[j]["priority"]] * arrive[j])
        m.AddCircuit(arcs)
        m.Add(sum(dist) <= max(0, int(d["free"] * 1000)))
        arcs_used += dist
    skipped = []
    for j, t in enumerate(tasks):
        done = m.NewBoolVar(f"done{j}")
        m.Add(sum(visits[j]) == done)
        skipped.append(10_000_000 * WEIGHT[t["priority"]] * done.Not())
    m.Minimize(sum(skipped) + sum(cost) + 20 * w_time * makespan + sum(w_energy * a for a in arcs_used) )
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = 5
    if solver.Solve(m) not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        st.warning("Optimiser found no plan in time, so the greedy plan is shown.")
        return greedy(state, tasks, blocked)
    orders = {d["id"]: [] for d in state}
    for i, d in enumerate(state):
        mine = [(j, v) for j in visits for v in visits[j] if v.Name() == f"v{i}_{j}" and solver.Value(v)]
        mine.sort(key=lambda p: solver.Value(arrivals[i, p[0]]))
        orders[d["id"]] = [tasks[j] for j, _ in mine]
    return orders

def fly(d, order, blocked, delay=0.0):
    now, pos, km = d["t0"] + delay, d["pos"], 0.0
    pts, done = [(now, pos)], []
    for t in order:
        route, length = astar(pos, t["pos"], blocked)
        for a, b in zip(route, route[1:]):
            now += math.dist(a, b) * CELL / d["speed"] * 60
            pts.append((now, b))
        now += SERVICE
        pos, km = t["pos"], km + length
        pts.append((now, pos))
        done.append((t, now))
    if RTB and pos != d["home"]:
        r = astar(pos, d["home"], blocked)
        if r:
            for a, b in zip(r[0], r[0][1:]):
                now += math.dist(a, b) * CELL / d["speed"] * 60
                pts.append((now, b))
            km += r[1]
    return {"d": d, "pts": d["past"] + pts, "done": done, "km": km, "delay": delay}

def where(pts, now):
    if now <= pts[0][0]:
        return pts[0][1]
    for (t1, a), (t2, b) in zip(pts, pts[1:]):
        if now <= t2:
            f = (now - t1) / (t2 - t1) if t2 > t1 else 1
            return (a[0] + (b[0]-a[0])*f, a[1] + (b[1]-a[1])*f)
    return pts[-1][1]

def clashes(a, b, sep, since):
    """Number of 3-second samples where two airborne drones are too close."""
    lo = max(a["pts"][0][0] + a["delay"], b["pts"][0][0] + b["delay"], since)
    hi = min(a["pts"][-1][0], b["pts"][-1][0])
    return sum(math.dist(where(a["pts"], lo+k*.05), where(b["pts"], lo+k*.05)) * CELL < sep
               for k in range(int(max(0, hi-lo) / .05)))

def simulate(state, orders, blocked, sep, resolve, since):
    flights = []
    urgent = lambda d: -max([WEIGHT[t["priority"]] for t in orders[d["id"]]], default=0)
    for d in sorted(state, key=urgent):
        for step in range(41):
            f = fly(d, orders[d["id"]], blocked, step * 0.25)
            if not resolve or not any(clashes(f, o, sep, since) for o in flights):
                break
        else:
            f = fly(d, orders[d["id"]], blocked)
        flights.append(f)
    bad = sum(clashes(a, b, sep, since) > 0 for i, a in enumerate(flights) for b in flights[i+1:])
    return sorted(flights, key=lambda f: f["d"]["id"]), bad

def metrics(flights, bad, tasks, runtime):
    done = [(t, at) for f in flights for t, at in f["done"]]
    total = sum(WEIGHT[t["priority"]] for t in tasks)
    got = sum(WEIGHT[t["priority"]] for t, _ in done)
    return {"Coverage (%)": 100*len(done)/len(tasks) if tasks else 0,
            "Priority coverage (%)": 100*got/total if total else 0,
            "Priority-weighted response (min)": sum(WEIGHT[t["priority"]]*a for t, a in done)/got if got else 0,
            "Completion time (min)": max([a for _, a in done], default=0),
            "Distance (km)": sum(f["km"] for f in flights),
            "Battery used (% points)": sum(f["km"]/f["d"]["max_range"]*100 for f in flights),
            "Drone pairs too close": bad, "Planner runtime (s)": runtime}

def run(state, tasks, blocked, sep, weights, since=0.0):
    out = {}
    for name in ("Greedy", "Optimised"):
        start = time.perf_counter()
        orders = greedy(state, tasks, blocked) if name == "Greedy" else optimise(state, tasks, blocked, *weights)
        runtime = time.perf_counter() - start
        flights, bad = simulate(state, orders, blocked, sep, True, since)
        raw = [fly(d, orders[d["id"]], blocked) for d in state]
        m = metrics(flights, bad, tasks, runtime)
        done = [(t, at) for f in flights for t, at in f["done"]]
        missed = sum(WEIGHT[t["priority"]] for t in tasks) - sum(WEIGHT[t["priority"]] for t, _ in done)
        m["Objective score (lower is better)"] = (166667*missed + sum(WEIGHT[t["priority"]]*a for t, a in done)
            + 20*weights[0]*m["Completion time (min)"] + 16.67*weights[1]*m["Distance (km)"])
        m["Conflicts before resolution"] = sum(clashes(a, b, sep, since) > 0 for i, a in enumerate(raw) for b in raw[i+1:])
        zone = sum(any(p in blocked and at > since for at, p in f["pts"]) for f in flights)
        power = sum(f["km"] > f["d"]["free"] + 1e-6 for f in flights)
        m["No-fly zone violations"], m["Battery/range violations"] = zone, power
        m["Total constraint violations"] = zone + power + bad
        out[name] = (flights, m, raw)
    return out

def draw(flights, tasks, blocked):
    fig = go.Figure()
    for i, f in enumerate(flights):
        xs, ys = zip(*[p for _, p in f["pts"]])
        fig.add_scatter(x=xs, y=ys, mode="lines", name=f["d"]["id"] + " route", line=dict(color=COLORS[i % 8]))
    fig.add_scatter(x=[t["pos"][0] for t in tasks], y=[t["pos"][1] for t in tasks], mode="markers+text", name="Tasks",
                    text=[f"{t['id']} {t['priority']}" for t in tasks], textposition="top center",
                    marker=dict(symbol="star", size=14, color="#f2b700"))
    def drones(now):
        p = [where(f["pts"], now) for f in flights]
        return go.Scatter(x=[a[0] for a in p], y=[a[1] for a in p], mode="markers+text", name="Drones",
                          text=[f["d"]["id"] for f in flights], textposition="bottom center",
                          marker=dict(size=16, color=COLORS[:len(flights)] if len(flights) <= 8 else None))
    fig.add_trace(drones(0))
    end = max([f["pts"][-1][0] for f in flights], default=0)
    fig.frames = [go.Frame(data=[drones(end*k/100)], traces=[len(fig.data)-1], name=str(k)) for k in range(101)]
    for x, y in blocked:
        fig.add_shape(type="rect", x0=x-.5, x1=x+.5, y0=y-.5, y1=y+.5, line_width=0,
                      fillcolor="rgba(214,39,40,0.3)", layer="below")
    fig.update_layout(height=650, legend=dict(orientation="h"), updatemenus=[dict(type="buttons", x=0, y=1.12, buttons=[
        dict(label="Play", method="animate", args=[None, dict(frame=dict(duration=80, redraw=False),
             transition=dict(duration=0))])])])
    fig.update_layout(paper_bgcolor="#f3efff", plot_bgcolor="#e6f7ff", font=dict(color="#222244"))
    fig.update_xaxes(range=[-1, GRID], constrain="domain")
    fig.update_yaxes(range=[-1, GRID], scaleanchor="x")
    return fig

st.set_page_config(page_title="Drone Fleet Mission Planner", layout="wide")
st.markdown("""<style>
.banner{background:linear-gradient(100deg,#5b2be0,#e0338f 55%,#ff8a00);color:#fff;padding:26px 30px;border-radius:18px;margin-bottom:18px}
.banner h1{color:#fff;margin:0;padding:0;font-size:2.1rem}.banner p{margin:6px 0 0}
.card{color:#fff;border-radius:16px;padding:16px 18px;margin-bottom:10px}.card b{display:block;font-size:2rem}
h3{border-left:8px solid #e0338f;padding-left:12px!important;border-radius:4px}
[data-testid="stSidebar"]{background-image:linear-gradient(180deg,rgba(91,43,224,.22),rgba(0,180,170,.22))}
button[data-baseweb="tab"]{background:rgba(91,43,224,.14);border-radius:10px 10px 0 0;padding:0 18px;margin-right:4px}
button[data-baseweb="tab"][aria-selected="true"]{background:#5b2be0}
button[data-baseweb="tab"][aria-selected="true"] p{color:#fff}
.stDownloadButton button{background:linear-gradient(90deg,#00a896,#1e7fe0);color:#fff;border:0}
</style><div class="banner"><h1>🚁 Drone fleet mission planner</h1>
<p>Plan flood inspections, avoid no-fly zones and replan when conditions change.</p></div>""", unsafe_allow_html=True)
drone_df = pd.DataFrame([["D01",2,2,100,50,20,"Camera"], ["D02",37,2,80,40,15,"Thermal"], ["D03",2,37,60,35,12,"Camera"],
    ["D04",37,37,90,45,18,"Multispectral"], ["D05",20,2,70,30,10,"Thermal"]],
    columns=["id","x","y","battery","speed","max_range","sensor"])
task_df = pd.DataFrame([["T01",10,20,"Thermal","Critical"], ["T02",15,30,"Camera","High"], ["T03",30,33,"Camera","Medium"],
    ["T04",34,20,"Multispectral","High"], ["T05",25,8,"Thermal","Low"], ["T06",6,12,"Camera","Low"],
    ["T07",22,22,"Multispectral","Medium"], ["T08",33,10,"Thermal","Critical"]], columns=["id","x","y","sensor","priority"])
zone_df = pd.DataFrame([[8,8,14,16], [18,25,27,29], [27,12,30,24]], columns=["x1","y1","x2","y2"])
sample = st.sidebar.radio("Sample data", ["Near vs far demo", "Full mission"])
mode = st.sidebar.radio("Assignment rule", ["Nearest drone first", "Multi-objective optimised"])
chosen = "Greedy" if mode == "Nearest drone first" else "Optimised"
if sample == "Near vs far demo":
    drone_df = pd.DataFrame([["D01",6,6,100,40,20,"Thermal"], ["D02",34,30,100,40,20,"Thermal"],
        ["D03",6,34,100,40,20,"Camera"], ["D04",34,8,100,40,20,"Camera"]], columns=drone_df.columns)
    task_df = pd.DataFrame([["T01",12,10,"Thermal","Critical"], ["T02",12,30,"Camera","High"]], columns=task_df.columns)
    zone_df = pd.DataFrame([[18,16,22,24]], columns=zone_df.columns)
pick = lambda name, opts: st.column_config.SelectboxColumn(name, options=list(opts), required=True)
a, b, c = st.tabs(["Drones", "Tasks", "No-fly zones"])
with a:
    drone_df = st.data_editor(drone_df, num_rows="dynamic", column_config={"sensor": pick("sensor", SENSORS)})
with b:
    task_df = st.data_editor(task_df, num_rows="dynamic",
                             column_config={"sensor": pick("sensor", SENSORS), "priority": pick("priority", WEIGHT)})
with c:
    zone_df = st.data_editor(zone_df, num_rows="dynamic")

s = st.sidebar
s.header("Planning")
weights = (s.slider("Importance of completion time", 0, 20, 5), s.slider("Importance of energy", 0, 20, 1))
sep = s.slider("Minimum separation (km)", 0.0, 1.0, 0.3, 0.05)
s.header("Live event")
event = s.selectbox("What happens?", ["Nothing", "Emergency task", "Route blocked", "Battery drop"])

RTB = s.checkbox("Return to base after tasks", True)
reserve = s.slider("Battery reserve (%)", 0, 30, 10)
blocked = cells(zone_df)
drones = clean(drone_df, "Drone", blocked)
tasks = clean(task_df, "Task", blocked)
state = [{**d, "free": d["max_range"]*max(0, d["battery"]-reserve)/100, "home": d["pos"], "t0": 0.0, "past": []} for d in drones]
result = run(state, tasks, blocked, sep, weights)
shown_tasks = tasks
used = state

if event != "Nothing":
    now = s.slider("Minute of the event", 0.0, 30.0, 3.0, 0.5)
    new_blocked, extra, low = blocked, [], None
    if event == "Emergency task":
        p = (s.number_input("x", 0, GRID-1, 20), s.number_input("y", 0, GRID-1, 15))
        extra = [{"id": "SOS", "pos": p, "sensor": s.selectbox("Sensor needed", SENSORS, 1), "priority": "Critical"}]
    elif event == "Route blocked":
        x1, y1 = s.number_input("Zone left x", 0, GRID-1, 16), s.number_input("Zone bottom y", 0, GRID-1, 16)
        size = s.number_input("Zone size", 1, 15, 5)
        new_blocked = blocked | cells(pd.DataFrame([[x1, y1, x1+size-1, y1+size-1]], columns=["x1","y1","x2","y2"]))
    elif drones:
        low = (s.selectbox("Drone", [d["id"] for d in drones]), s.slider("Battery now (%)", 0, 100, 5))
    after, finished, trapped = [], set(), False
    for f in result[chosen][0]:
        d = f["d"]
        past = [p for p in f["pts"] if p[0] <= now] or f["pts"][:1]
        pos = past[-1][1]
        trapped |= pos in new_blocked
        flown = sum(math.dist(u[1], v[1]) for u, v in zip(past, past[1:])) * CELL
        finished |= {t["id"] for t, at in f["done"] if at <= now}
        free = d["free"] - flown
        if low and low[0] == d["id"]:
            free = d["max_range"]*max(0, low[1]-reserve)/100
        after.append({**d, "pos": pos, "free": free, "t0": now, "past": past})
    if trapped:
        st.error("A drone is already inside that zone. Move the zone or choose another minute.")
    else:
        blocked = new_blocked
        remaining = [t for t in tasks if t["id"] not in finished] + extra
        shown_tasks = tasks + extra
        result = run(after, remaining, blocked, sep, weights, now)
        st.info(f"Replanned at minute {now}. Already completed: {', '.join(sorted(finished)) or 'none'}. "
                "Figures below cover the remaining mission.")
        tasks = remaining
        used = after

flights, m = result[chosen][:2]
cards = [("🎯 Coverage", f"{m['Coverage (%)']:.0f}%", "#1e7fe0,#00b4d8"),
         ("🚨 Priority coverage", f"{m['Priority coverage (%)']:.0f}%", "#e0338f,#ff5e62"),
         ("⏱️ Completion time", f"{m['Completion time (min)']:.1f} min", "#d96a00,#ff9e00"),
         ("🛡️ Drone pairs too close", f"{m['Drone pairs too close']}", "#008f5d,#00b894")]
for col, (title, value, colours) in zip(st.columns(4), cards):
    col.markdown(f'<div class="card" style="background:linear-gradient(135deg,{colours})">{title}<b>{value}</b></div>',
                 unsafe_allow_html=True)
fig = draw(flights, shown_tasks, blocked)
rows = []
def label(x, y, text, colour, task, line=None):
    xs, ys = ([line[0][0], x, line[1][0]], [line[0][1], y, line[1][1]]) if line else ([x], [y])
    fig.add_scatter(x=xs, y=ys, mode="lines+markers+text" if line else "markers+text",
                    text=["", text, ""] if line else [text], textposition="top center", textfont=dict(color="#111"),
                    marker=dict(size=4, color=colour), line=dict(color=colour, dash="dot"),
                    name=f"📏 {task} distance", legendgroup=task, visible="legendonly",
                    showlegend=not any(tr.legendgroup == task for tr in fig.data))
for i, f in enumerate(flights):
    d = next(u for u in used if u["id"] == f["d"]["id"])
    pos, origin = d["pos"], "its current position"
    for t, at_time in f["done"]:
        path, km = astar(pos, t["pos"], blocked)
        mid = path[len(path)//2]
        label(mid[0], mid[1], f"{d['id']} → {t['id']}: {km:.2f} km", COLORS[i % 8], t["id"])
        others = {}
        for u in used:
            r = astar(u["pos"], t["pos"], blocked)
            if u["id"] != d["id"] and u["sensor"] == t["sensor"] and r:
                others[u["id"]] = r[1]
                label((u["pos"][0]+t["pos"][0])/2, (u["pos"][1]+t["pos"][1])/2,
                      f"{u['id']}: {r[1]:.2f} km (not chosen)", "gray", t["id"], (u["pos"], t["pos"]))
        why = f"{d['id']} has the required {t['sensor']} sensor and enough range. It flies {km:.2f} km from {origin}. "
        if not others:
            why += "No other drone with this sensor can reach the task."
        else:
            why += "Other matching drones: " + ", ".join(f"{k} is {v:.2f} km away" for k, v in others.items()) + ". "
            if km <= min(others.values()):
                why += "It was chosen as the shortest distance."
            elif chosen == "Optimised":
                why += "The optimiser chose it to balance priority, time and energy across all tasks."
            else:
                why += "The closer drone was busy elsewhere or short of range when this task was assigned."
        rows.append({"Drone": d["id"], "Task": t["id"], "Priority": t["priority"], "Distance (km)": round(km, 2),
                     "Done at (min)": round(at_time, 1), "Departure delay (min)": f["delay"], "Why this drone": why})
        pos, origin = t["pos"], t["id"]
st.plotly_chart(fig, theme=None)
st.subheader("Greedy compared with optimised")
table = pd.DataFrame({k: v[1] for k, v in result.items()}).round(2)
keys = ["Priority-weighted response (min)", "Completion time (min)", "Distance (km)"]
bars = go.Figure([go.Bar(name=n, x=["Response (min)", "Completion (min)", "Distance (km)"],
                         y=[result[n][1][k] for k in keys], marker_color=colour, texttemplate="%{y:.1f}")
                  for n, colour in (("Greedy", "#ff8a00"), ("Optimised", "#5b2be0"))])
bars.update_layout(height=360, barmode="group", paper_bgcolor="#fff6ea", plot_bgcolor="#fff6ea",
                   font=dict(color="#222244"), margin=dict(t=30, b=20))
st.plotly_chart(bars, theme=None)
st.dataframe(table)
st.subheader("Conflicts and how they were resolved")
raw = result[chosen][2]
since = now if event != "Nothing" and not trapped else 0.0
found = []
for i, a in enumerate(raw):
    for b in raw[i+1:]:
        ids = a["d"]["id"], b["d"]["id"]
        final = {f["d"]["id"]: f for f in flights}
        x, y = final[ids[0]], final[ids[1]]
        shared = {p for _, p in a["pts"]} & {p for _, p in b["pts"]}
        if clashes(a, b, sep, since):
            if clashes(x, y, sep, since):
                fix = "NOT resolved: change start positions or separation"
            else:
                fix = "Resolved: " + ", ".join(f"{f['d']['id']} delayed {f['delay']:.2f} min" for f in (x, y) if f["delay"])
            found.append({"Drones": " and ".join(ids), "Type": "Separation violation", "Outcome": fix})
        elif shared:
            found.append({"Drones": " and ".join(ids), "Type": f"Routes overlap in {len(shared)} cells",
                          "Outcome": "No action: never too close at the same time"})
if found:
    st.dataframe(pd.DataFrame(found), hide_index=True)
else:
    st.success("No overlapping routes or separation violations in this plan.")
st.subheader("Assignments")
for r in rows:
    with st.expander(f"{r['Task']} → {r['Drone']}: why, and how far?"):
        st.write(r["Why this drone"])
log = pd.DataFrame(rows)
tint = {"Critical": "#ffc9c9", "High": "#ffe0b3", "Medium": "#fff3b0", "Low": "#c8f0d0"}
shown = log.drop(columns=["Distance (km)", "Why this drone"], errors="ignore")
st.dataframe(shown.style.apply(lambda r: [f"background-color:{tint[r['Priority']]};color:#111"] * len(r), axis=1)
             if len(shown) else shown, hide_index=True)
assigned = {t["id"] for f in flights for t, _ in f["done"]}
for t in tasks:
    if t["id"] not in assigned:
        st.error(f"{t['id']} not assigned: no suitable drone has the sensor, range and a clear route.")
st.download_button("Download results CSV", log.to_csv(index=False), "mission_results.csv")
