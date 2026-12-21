import heapq
import json
import csv
import os

# 1. WAREHOUSE GRID SETUP
ROWS, COLS = 20, 20
warehouse = [[0 for _ in range(COLS)] for _ in range(ROWS)]

shelf_cols = [2, 3, 6, 7, 11, 12, 16, 17]
shelf_rows = list(range(2, 6)) + list(range(8, 12)) + list(range(14, 18))

obstacles = []
for r in shelf_rows:
    for c in shelf_cols:
        obstacles.append((r, c))

for c in range(0, 20):
    obstacles.append((0, c))
for c in range(0, 20):
    obstacles.append((19, c))
for r in range(0, 20):
    obstacles.append((r, 0))
for r in range(0, 20):
    obstacles.append((r, 19))

obstacles = list(set(obstacles))
safe_cells = [(1,1),(1,18),(18,1),(18,18),(1,9),(1,10),(18,9),(18,10)]
obstacles = [o for o in obstacles if o not in safe_cells]

for r, c in obstacles:
    warehouse[r][c] = 1


# 2. A* PATH PLANNING (Module 2 - Informed Search)
def heuristic(a, b):
    """Manhattan distance heuristic for A*"""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def astar(start, goal, grid, reserved_cells=None):
    """
    A* Search Algorithm.
    reserved_cells: other robots' positions, treated as costly (not hard-blocked)
    so robots can still reach goals even if another robot is sitting on them,
    but will prefer paths that go around. This handles same-destination conflicts.
    """
    if reserved_cells is None:
        reserved_cells = set()

    if grid[goal[0]][goal[1]] == 1:
        return [start]

    pq = []
    heapq.heappush(pq, (0, start))
    came_from = {}
    cost = {start: 0}

    while pq:
        _, current = heapq.heappop(pq)
        if current == goal:
            break

        for dx, dy in [(1,0),(-1,0),(0,1),(0,-1)]:
            nx, ny = current[0] + dx, current[1] + dy
            if 0 <= nx < ROWS and 0 <= ny < COLS and grid[nx][ny] == 0:
                extra_cost = 8 if (nx, ny) in reserved_cells else 0
                new_cost = cost[current] + 1 + extra_cost
                if (nx, ny) not in cost or new_cost < cost[(nx, ny)]:
                    cost[(nx, ny)] = new_cost
                    priority = new_cost + heuristic(goal, (nx, ny))
                    heapq.heappush(pq, (priority, (nx, ny)))
                    came_from[(nx, ny)] = current

    if goal not in came_from and goal != start:
        return [start]

    path = []
    node = goal
    while node != start:
        path.append(node)
        node = came_from[node]
    path.append(start)
    path.reverse()
    return path


# 3. PRIORITY-WEIGHTED HILL-CLIMBING TASK ALLOCATOR
#    (Module 3 - Local Search)

# Priority levels and their weights.
# Higher priority = lower weight = robot is more "pulled" toward it.
PRIORITY_LEVELS = {"high": 1, "medium": 2, "low": 3}

def priority_cost(robot, order):
    """
    Combined cost function for Hill-Climbing:
        cost = distance_to_pickup * priority_weight

    High priority orders have weight 1 (full urgency).
    Medium priority orders have weight 2 (moderate urgency).
    Low priority orders have weight 3 (least urgency).

    This means the algorithm doesn't just assign the closest robot —
    it assigns the robot whose distance × urgency is minimized,
    so a robot slightly farther away will still be preferred for
    a high-priority order over a closer robot handling a low-priority one.
    """
    weight = PRIORITY_LEVELS.get(order.get("priority", "medium"), 2)
    dist   = heuristic(tuple(robot.position), tuple(order["pickup"]))
    return dist * weight


def hill_climbing_assign(robots, order):
    """
    Priority-Weighted Hill-Climbing local search to assign an order
    to the best robot.

    - Search space : all robots
    - State value  : distance × priority_weight
    - Neighbour    : any other robot
    - Move         : switch to neighbour if it has lower cost
    - Termination  : no neighbour improves cost (local optimum)

    Strongly prefers free robots. Falls back to least-busy if all occupied.
    Returns the index of the chosen robot.
    """
    free = [(i, r) for i, r in enumerate(robots) if not r.busy]
    pool = free if free else list(enumerate(robots))

    best_idx  = pool[0][0]
    best_cost = priority_cost(robots[best_idx], order)

    improved = True
    while improved:
        improved = False
        for idx, robot in pool:
            c = priority_cost(robot, order)
            if c < best_cost:
                best_cost = c
                best_idx  = idx
                improved  = True

    print(f"  [Hill-Climbing] Order pickup={list(order['pickup'])} "
          f"priority={order.get('priority','medium')} "
          f"→ {robots[best_idx].name} (cost={best_cost})")
    return best_idx


# 4. ROBOT AGENT (Module 6 - Multiagent)

class Robot:
    def __init__(self, start, name):
        self.position       = list(start)
        self.name           = name
        self.busy           = False
        self.remaining_path = []
        self.timeline       = []
        self.order_queue    = []
        self.current_order  = None
        self.status         = "idle"

    def _reserved(self, other_positions):
        return set(tuple(p) for p in other_positions)

    def _trim_start(self, path):
        if path and list(path[0]) == self.position:
            return path[1:]
        return path

    def add_to_queue(self, order):
        self.order_queue.append(order)
        if not self.busy:
            self._begin_next_order([])

    def _begin_next_order(self, other_positions):
        if not self.order_queue:
            self.status = "idle"
            self.busy   = False
            self.current_order = None
            return
        self.current_order  = self.order_queue.pop(0)
        self.busy           = True
        self.status         = "moving_to_pickup"
        reserved            = self._reserved(other_positions)
        path = astar(tuple(self.position),
                     tuple(self.current_order["pickup"]),
                     warehouse, reserved)
        self.remaining_path = self._trim_start(path)
        print(f"  [A*] {self.name} → pickup {list(self.current_order['pickup'])}, "
              f"path steps: {len(self.remaining_path)}")

    def replan(self, other_positions):
        if self.status == "moving_to_pickup":
            target = tuple(self.current_order["pickup"])
        elif self.status == "moving_to_drop":
            target = tuple(self.current_order["drop"])
        else:
            return
        reserved = self._reserved(other_positions)
        path = astar(tuple(self.position), target, warehouse, reserved)
        self.remaining_path = self._trim_start(path)
        print(f"  [Multiagent] {self.name} replanned path around collision.")

    def step(self, other_positions, step_num):
        if not self.busy or self.current_order is None:
            self._record(step_num)
            return

        order = self.current_order

        if self.remaining_path:
            next_cell = self.remaining_path[0]
            if list(next_cell) in other_positions:
                self.replan(other_positions)
                if self.remaining_path and list(self.remaining_path[0]) in other_positions:
                    print(f"  [Multiagent] {self.name} waiting at "
                          f"{self.position} (still blocked).")
                    self._record(step_num)
                    return

        if self.remaining_path:
            self.position = list(self.remaining_path.pop(0))

        if (self.status == "moving_to_pickup"
                and self.position == list(order["pickup"])
                and not self.remaining_path):
            self.status = "picked"
            print(f"  [Agent] {self.name} picked item at {self.position}")
            self._record(step_num)
            self.status = "moving_to_drop"
            reserved = self._reserved(other_positions)
            path = astar(tuple(self.position),
                         tuple(order["drop"]),
                         warehouse, reserved)
            self.remaining_path = self._trim_start(path)
            print(f"  [A*] {self.name} → drop {list(order['drop'])}, "
                  f"path steps: {len(self.remaining_path)}")
            return

        if (self.status == "moving_to_drop"
                and self.position == list(order["drop"])
                and not self.remaining_path):
            self.status = "delivered"
            print(f"  [Agent] {self.name} delivered to {self.position}")
            self._record(step_num)
            self._begin_next_order(other_positions)
            return

        self._record(step_num)

    def _record(self, step_num):
        order = self.current_order or {"pickup": [], "drop": []}
        self.timeline.append({
            "step":     step_num,
            "pos":      list(self.position),
            "status":   self.status,
            "pickup":   list(order.get("pickup", [])),
            "drop":     list(order.get("drop",   [])),
            "priority": order.get("priority", "medium")
        })

    def is_fully_done(self):
        return not self.busy and not self.order_queue



# 5. SIMULATION BUILDER
def build_simulation(orders, robot_starts):
    robots = [Robot(start, f"Agent-{i+1}") for i, start in enumerate(robot_starts)]

    for robot in robots:
        robot.timeline.append({
            "step": 0, "pos": list(robot.position),
            "status": "idle", "pickup": [], "drop": [], "priority": "medium"
        })

    print("\n[Hill-Climbing] Distributing all orders to robots...")
    for order in orders:
        best_idx = hill_climbing_assign(robots, order)
        robots[best_idx].add_to_queue(order)

    for robot in robots:
        count = len(robot.order_queue) + (1 if robot.busy else 0)
        print(f"  {robot.name} assigned {count} order(s)")

    print(f"\n[Simulation] Starting — {len(orders)} orders across "
          f"{len(robots)} robots...\n")

    step = 1
    max_steps = 800

    while step < max_steps:
        for i, robot in enumerate(robots):
            other_pos = [robots[j].position for j in range(len(robots)) if j != i]
            robot.step(other_pos, step)

        if all(r.is_fully_done() for r in robots):
            print(f"\n[Simulation] All {len(orders)} orders completed at step {step}.")
            break

        step += 1
    else:
        print(f"\n[Simulation] Hit max steps ({max_steps}). "
              f"Some orders may not have completed.")

    max_step = max(e["step"] for r in robots for e in r.timeline)
    timeline_index = {}
    for robot in robots:
        for entry in robot.timeline:
            timeline_index[(robot.name, entry["step"])] = entry

    last_state = {r.name: r.timeline[0] for r in robots}
    unified_steps = []

    for s in range(max_step + 1):
        step_data = {"step": s}
        for robot in robots:
            entry = timeline_index.get((robot.name, s))
            if entry:
                last_state[robot.name] = entry
            step_data[robot.name] = {
                "pos":      list(last_state[robot.name]["pos"]),
                "status":   last_state[robot.name]["status"],
                "pickup":   list(last_state[robot.name]["pickup"]),
                "drop":     list(last_state[robot.name]["drop"]),
                "priority": last_state[robot.name].get("priority", "medium")
            }
        unified_steps.append(step_data)

    return {
        "grid":      {"rows": ROWS, "cols": COLS},
        "obstacles": obstacles,
        "robots":    [r.name for r in robots],
        "orders":    [{"pickup":   list(o["pickup"]),
                       "drop":     list(o["drop"]),
                       "priority": o.get("priority", "medium")}
                      for o in orders],
        "steps":     unified_steps,
        "summary": {
            "total_orders": len(orders),
            "total_steps":  max_step,
            "robots_used":  len(robots),
            "algorithms": [
                "A* Search (path planning)",
                "Priority-Weighted Hill-Climbing (task allocation)",
                "Multiagent coordination (collision avoidance)"
            ]
        }
    }


# 6. CSV LOADER
def load_orders_from_csv(filepath):
    """
    Load orders from a CSV file.

    Expected columns (in any order):
        pickup_row, pickup_col, drop_row, drop_col, priority

    priority must be: high | medium | low  (default: medium if missing)

    Example CSV:
        pickup_row,pickup_col,drop_row,drop_col,priority
        3,2,15,7,high
        8,6,18,12,medium
        5,11,1,9,low

    Rows with invalid coordinates or obstacles are skipped with a warning.
    """
    orders = []
    with open(filepath, newline='') as f:
        reader = csv.DictReader(f)
        for i, row in enumerate(reader, start=1):
            try:
                px = int(row["pickup_row"])
                py = int(row["pickup_col"])
                dx = int(row["drop_row"])
                dy = int(row["drop_col"])
                priority = row.get("priority", "medium").strip().lower()
                if priority not in PRIORITY_LEVELS:
                    print(f"  [CSV] Row {i}: unknown priority '{priority}', defaulting to 'medium'.")
                    priority = "medium"
            except (KeyError, ValueError):
                print(f"  [CSV] Row {i}: missing or invalid fields — skipped.")
                continue

            if not (1 <= px <= 18 and 1 <= py <= 18 and 1 <= dx <= 18 and 1 <= dy <= 18):
                print(f"  [CSV] Row {i}: coordinates out of range (1-18) — skipped.")
                continue
            if warehouse[px][py] == 1:
                print(f"  [CSV] Row {i}: pickup ({px},{py}) is an obstacle — skipped.")
                continue
            if warehouse[dx][dy] == 1:
                print(f"  [CSV] Row {i}: drop ({dx},{dy}) is an obstacle — skipped.")
                continue

            orders.append({"pickup": (px, py), "drop": (dx, dy), "priority": priority})
            print(f"  [CSV] Order {len(orders)} loaded — "
                  f"pickup=({px},{py}) drop=({dx},{dy}) priority={priority}")

    return orders


# 7. MANUAL ORDER INPUT
def load_orders_manually():
    orders = []
    num_orders = int(input("\nEnter number of orders: "))
    for i in range(num_orders):
        print(f"\nOrder {i+1}:")
        while True:
            try:
                px = int(input("  Pickup row (1-18): "))
                py = int(input("  Pickup col (1-18): "))
                dx = int(input("  Drop   row (1-18): "))
                dy = int(input("  Drop   col (1-18): "))
                priority = input("  Priority (high / medium / low) [default: medium]: ").strip().lower()
                if priority not in PRIORITY_LEVELS:
                    priority = "medium"
                if not (1 <= px <= 18 and 1 <= py <= 18 and 1 <= dx <= 18 and 1 <= dy <= 18):
                    print("  ! Values must be between 1 and 18.")
                    continue
                if warehouse[px][py] == 1:
                    print(f"  ! Pickup ({px},{py}) is an obstacle. Try again.")
                    continue
                if warehouse[dx][dy] == 1:
                    print(f"  ! Drop ({dx},{dy}) is an obstacle. Try again.")
                    continue
                orders.append({"pickup": (px, py), "drop": (dx, dy), "priority": priority})
                print(f"\n  ✔  Order {i+1} SUBMITTED!")
                print(f"  +-----------------------------------------+")
                print(f"  |  Pickup   : row {px}, col {py}")
                print(f"  |  Drop     : row {dx}, col {dy}")
                print(f"  |  Priority : {priority.upper()}")
                print(f"  |  Status   : QUEUED  (pending dispatch)")
                print(f"  +-----------------------------------------+")
                break
            except (ValueError, IndexError):
                print("  ! Invalid input. Enter integers between 1 and 18.")
    return orders


# 8. ENTRY POINT
print("=" * 60)
print("   AI WAREHOUSE PATH OPTIMIZATION SYSTEM")
print("   Algorithms: A* Search | Priority-Weighted Hill-Climbing")
print("              | Multiagent Coordination")
print("=" * 60)

print("\nHow would you like to enter orders?")
print("  [1] Load from CSV file")
print("  [2] Enter manually")
mode = input("\nChoice (1 or 2): ").strip()

orders = []

if mode == "1":
    csv_path = input("Enter CSV file path (e.g. orders.csv): ").strip()
    if not os.path.exists(csv_path):
        print(f"  ! File '{csv_path}' not found. Falling back to manual input.")
        orders = load_orders_manually()
    else:
        print(f"\n[CSV] Loading orders from '{csv_path}'...")
        orders = load_orders_from_csv(csv_path)
        if not orders:
            print("  ! No valid orders found in CSV. Falling back to manual input.")
            orders = load_orders_manually()
else:
    orders = load_orders_manually()

# Full order summary
print("\n" + "=" * 60)
print("  ALL ORDERS SUBMITTED")
print("=" * 60)
for idx, o in enumerate(orders):
    print(f"  Order {idx+1}:  Pickup ({o['pickup'][0]},{o['pickup'][1]})  "
          f"->  Drop ({o['drop'][0]},{o['drop'][1]})  "
          f"[{o.get('priority','medium').upper()}]")
print(f"\n  Total: {len(orders)} order(s) queued for dispatch.")
print("=" * 60)

robot_starts = [(1, 1), (18, 18)]

print("\n[System] Running simulation...")
sim = build_simulation(orders, robot_starts)

with open("simulation.json", "w") as f:
    json.dump(sim, f, indent=2)

print("\n[System] Done! Saved to simulation.json")
print(f"  Total steps  : {sim['summary']['total_steps']}")
print(f"  Orders done  : {sim['summary']['total_orders']}")
print("\n  Open index.html in your browser to visualise!")

