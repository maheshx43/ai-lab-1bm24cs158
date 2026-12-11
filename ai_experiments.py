"""Artificial Intelligence Lab. Run a program with: python ai_experiments.py 1"""

import argparse
from heapq import heappop, heappush
from itertools import count, product
from math import exp, inf
from random import Random


# PROGRAM 1
WIN_LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8),
             (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))


def winner(board):
    return next((board[a] for a, b, c in WIN_LINES
                 if board[a] == board[b] == board[c] != "."), None)


def tic_tac_toe(moves):
    board = ["."] * 9
    player = "X"
    for position in moves:
        if not 1 <= position <= 9 or board[position - 1] != ".":
            raise ValueError(f"Illegal move: {position}")
        board[position - 1] = player
        if winner(board):
            return board, player
        player = "O" if player == "X" else "X"
    return board, "Draw" if "." not in board else "In progress"


def play_tic_tac_toe():
    moves = []
    while True:
        board, outcome = tic_tac_toe(moves)
        show_grid([c if c != "." else i for i, c in enumerate(board, 1)], 3)
        if outcome != "In progress":
            print("Outcome:", outcome)
            return
        player = "O" if len(moves) % 2 else "X"
        try:
            move = int(input(f"{player}, choose a free square: "))
            tic_tac_toe([*moves, move])
        except ValueError:
            print("Enter the number of a free square.")
        except EOFError:
            return
        else:
            moves.append(move)


def vacuum_agent(room_a, room_b, start):
    dirty = {"A": room_a, "B": room_b}
    room = start
    actions = []
    while any(dirty.values()):
        if dirty[room]:
            dirty[room] = False
            actions.append(f"Clean {room}")
        else:
            room = "B" if room == "A" else "A"
            actions.append(f"Move to {room}")
    return actions, dirty


def program_1():
    moves = (1, 5, 4, 8, 7)
    board, outcome = tic_tac_toe(moves)
    print("Tic-Tac-Toe moves:", ", ".join(map(str, moves)))
    show_grid(board, 3)
    print("Outcome:", outcome)
    print("Vacuum input: both rooms dirty, start A")
    actions, rooms = vacuum_agent(True, True, "A")
    print("Actions:", " -> ".join(actions))
    print("Final:", ", ".join(f"{r} clean" for r, dirty in rooms.items()
                             if not dirty))


# PROGRAM 2
PUZZLE_START = (1, 3, 6, 5, 0, 2, 4, 7, 8)
PUZZLE_GOAL = (1, 2, 3, 4, 5, 6, 7, 8, 0)


def puzzle_neighbours(state):
    blank = state.index(0)
    row, col = divmod(blank, 3)
    for action, dr, dc in (("U", -1, 0), ("L", 0, -1),
                           ("D", 1, 0), ("R", 0, 1)):
        new_row, new_col = row + dr, col + dc
        if 0 <= new_row < 3 and 0 <= new_col < 3:
            swap = 3 * new_row + new_col
            child = list(state)
            child[blank], child[swap] = child[swap], child[blank]
            yield action, tuple(child)


def depth_first(start, goal, limit):
    path_states = {start}
    actions = []
    expanded = 0

    def visit(state, remaining):
        nonlocal expanded
        expanded += 1
        if state == goal:
            return tuple(actions)
        if remaining == 0:
            return None
        for action, child in puzzle_neighbours(state):
            if child in path_states:
                continue
            path_states.add(child)
            actions.append(action)
            result = visit(child, remaining - 1)
            if result is not None:
                return result
            actions.pop()
            path_states.remove(child)
        return None

    return visit(start, limit), expanded


def iterative_deepening(start, goal, max_depth):
    expanded = 0
    for limit in range(max_depth + 1):
        actions, visits = depth_first(start, goal, limit)
        expanded += visits
        if actions is not None:
            return actions, expanded
    return None, expanded


def program_2():
    show_puzzle_start()
    for name, search in [("DFS (depth limit 12)", depth_first),
                         ("Iterative deepening", iterative_deepening)]:
        actions, visits = search(PUZZLE_START, PUZZLE_GOAL, 12)
        show_puzzle_result(name, actions, visits)


# PROGRAM 3
def misplaced(state, goal):
    return sum(tile != target for tile, target in zip(state, goal) if tile)


def manhattan(state, goal):
    positions = {tile: divmod(i, 3) for i, tile in enumerate(goal)}
    total = 0
    for i, tile in enumerate(state):
        if tile:
            row, col = divmod(i, 3)
            goal_row, goal_col = positions[tile]
            total += abs(row - goal_row) + abs(col - goal_col)
    return total


def a_star(start, goal, heuristic):
    order = count()
    frontier = [(heuristic(start, goal), next(order), 0, start, ())]
    best_cost = {start: 0}
    expanded = 0
    while frontier:
        _, _, cost, state, actions = heappop(frontier)
        if cost != best_cost[state]:
            continue
        expanded += 1
        if state == goal:
            return actions, expanded
        for action, child in puzzle_neighbours(state):
            new_cost = cost + 1
            if new_cost < best_cost.get(child, inf):
                best_cost[child] = new_cost
                priority = new_cost + heuristic(child, goal)
                heappush(frontier, (priority, next(order), new_cost, child,
                                    actions + (action,)))
    return None, expanded


def program_3():
    show_puzzle_start()
    for name, h in [("Misplaced tiles", misplaced), ("Manhattan", manhattan)]:
        print(f"{name} initial h: {h(PUZZLE_START, PUZZLE_GOAL)}")
        actions, visits = a_star(PUZZLE_START, PUZZLE_GOAL, h)
        show_puzzle_result(name, actions, visits)


# PROGRAM 4
def attacking_pairs(board):
    return sum(board[a] == board[b] or abs(board[a] - board[b]) == b - a
               for a in range(len(board)) for b in range(a + 1, len(board)))


def hill_climb(initial):
    board = tuple(initial)
    cost = attacking_pairs(board)
    history = [cost]
    while cost:
        neighbours = (board[:col] + (row,) + board[col + 1:]
                      for col in range(len(board)) for row in range(len(board))
                      if row != board[col])
        best = min(neighbours, key=attacking_pairs)
        best_cost = attacking_pairs(best)
        if best_cost >= cost:
            break
        board, cost = best, best_cost
        history.append(cost)
    return board, history


def program_4():
    for initial in [(3, 1, 2, 0), (0, 0, 0, 0)]:
        board, history = hill_climb(initial)
        print("Initial rows:", initial)
        print("Attacking pairs:", " -> ".join(map(str, history)))
        print("Outcome:", "Solved" if history[-1] == 0 else "No improving move")
        show_queens(board)


# PROGRAM 5
def anneal_queens(n, seed=158, max_steps=12000):
    rng = Random(seed)
    board = tuple(rng.randrange(n) for _ in range(n))
    cost = attacking_pairs(board)
    best, best_cost = board, cost
    worse_moves = 0
    temperature = 5.0
    steps = 0
    while steps < max_steps and best_cost:
        col = rng.randrange(n)
        row = (board[col] + rng.randrange(1, n)) % n
        candidate = board[:col] + (row,) + board[col + 1:]
        candidate_cost = attacking_pairs(candidate)
        delta = candidate_cost - cost
        if delta <= 0 or rng.random() < exp(-delta / temperature):
            worse_moves += delta > 0
            board, cost = candidate, candidate_cost
            if cost < best_cost:
                best, best_cost = board, cost
        temperature = max(1e-9, temperature * 0.997)
        steps += 1
    return best, best_cost, steps, worse_moves


def program_5():
    board, cost, steps, worse = anneal_queens(8)
    print(f"Attempts: {steps}")
    print(f"Accepted worse moves: {worse}")
    print(f"Attacking pairs: {cost}")
    show_queens(board)


# PROGRAM 6
def entailment(symbols, knowledge_base, query):
    models = []
    counterexamples = []
    for truth_values in product((False, True), repeat=len(symbols)):
        model = dict(zip(symbols, truth_values))
        if knowledge_base(model):
            models.append(model)
            if not query(model):
                counterexamples.append(model)
    return models, counterexamples


def program_6():
    def kb(model):
        p, q, r = (model[symbol] for symbol in "PQR")
        return (not q or p) and (not p or not q) and (q or r)

    models, counterexamples = entailment("PQR", kb, lambda model: model["R"])
    print("KB: (Q -> P) AND (P -> NOT Q) AND (Q OR R)")
    print("Query: R")
    print("Satisfying models:")
    for model in models:
        print("  " + ", ".join(f"{key}={value}" for key, value in model.items()))
    print("Counterexamples:", len(counterexamples))
    print("KB entails R:", not counterexamples)
    for label, query in [("R -> P", lambda m: not m["R"] or m["P"]),
                         ("Q -> R", lambda m: not m["Q"] or m["R"])]:
        _, counterexamples = entailment("PQR", kb, query)
        print(f"KB entails {label}: {not counterexamples}")
        if counterexamples:
            print("  Counterexample:", counterexamples[0])


# PROGRAM 7
def is_variable(term):
    return isinstance(term, str) and term.startswith("?")


def substitute(term, bindings):
    while is_variable(term) and term in bindings:
        term = bindings[term]
    if isinstance(term, tuple):
        return (term[0], *(substitute(arg, bindings) for arg in term[1:]))
    return term


def occurs(variable, term):
    return (variable == term or
            isinstance(term, tuple) and any(occurs(variable, t) for t in term[1:]))


def unify(left, right, initial=None):
    bindings = dict(initial or {})
    pending = [(left, right)]
    while pending:
        left, right = (substitute(term, bindings) for term in pending.pop())
        if left == right:
            continue
        if is_variable(right) and not is_variable(left):
            left, right = right, left
        if is_variable(left):
            if occurs(left, right):
                return None
            bindings[left] = right
        elif (isinstance(left, tuple) and isinstance(right, tuple)
              and left[0] == right[0] and len(left) == len(right)):
            pending.extend(zip(left[1:], right[1:]))
        else:
            return None
    return {variable: substitute(term, bindings)
            for variable, term in bindings.items()}


def program_7():
    left = ("Eats", "?x", "Apple")
    right = ("Eats", "Riya", "?y")
    bindings = unify(left, right)
    print("Unify:", term_text(left), "with", term_text(right))
    print("Bindings:", ", ".join(f"{key} = {bindings[key]}"
                                 for key in sorted(bindings)))
    print("Terms agree after substitution:",
          substitute(left, bindings) == substitute(right, bindings))
    print("Occurs check rejects ?x = f(?x):", unify("?x", ("f", "?x")) is None)


# PROGRAM 8
def match_premises(premises, facts, bindings):
    if not premises:
        yield bindings
        return
    first, *remaining = premises
    for fact in facts:
        match = unify(first, fact, bindings)
        if match is not None:
            yield from match_premises(remaining, facts, match)


def forward_chain(facts, rules, query):
    known = list(dict.fromkeys(facts))
    derived = []
    while query not in known:
        additions = []
        for premises, conclusion in rules:
            for bindings in match_premises(premises, known, {}):
                fact = substitute(conclusion, bindings)
                if fact not in known and fact not in additions:
                    additions.append(fact)
        if not additions:
            break
        known.extend(additions)
        derived.extend(additions)
    return query in known, derived


def program_8():
    facts = [("American", "Robert"), ("Enemy", "CountryA", "America"),
             ("Missile", "M1"), ("Owns", "CountryA", "M1")]
    rules = [
        ([("Missile", "?m")], ("Weapon", "?m")),
        ([("Enemy", "?n", "America")], ("Hostile", "?n")),
        ([("Missile", "?m"), ("Owns", "CountryA", "?m")],
         ("Sells", "Robert", "?m", "CountryA")),
        ([("American", "?p"), ("Weapon", "?m"), ("Sells", "?p", "?m", "?n"),
          ("Hostile", "?n")], ("Criminal", "?p")),
    ]
    query = ("Criminal", "Robert")
    proved, derived = forward_chain(facts, rules, query)
    for fact in derived:
        print("Derived:", term_text(fact))
    print(f"Query {term_text(query)} proved: {proved}")


# PROGRAM 9
def resolve_pair(left, right):
    # Each literal is a sign and a flat predicate tuple.
    def rename(clause, suffix):
        return [(sign, (atom[0], *(t + suffix if is_variable(t) else t
                                  for t in atom[1:])))
                for sign, atom in clause]

    left, right = rename(left, "/L"), rename(right, "/R")
    for i, (sign, atom) in enumerate(left):
        for j, (other_sign, other_atom) in enumerate(right):
            if sign == other_sign:
                continue
            binding = unify(atom, other_atom)
            if binding is not None:
                rest = left[:i] + left[i + 1:] + right[:j] + right[j + 1:]
                result = [(flag, substitute(term, binding)) for flag, term in rest]
                yield tuple(dict.fromkeys(result))


def program_9():
    clauses = [
        ((False, ("Food", "?x")), (True, ("Likes", "John", "?x"))),
        ((False, ("Eats", "?y", "?z")), (True, ("Killed", "?y")),
         (True, ("Food", "?z"))),
        ((True, ("Eats", "Anil", "Peanuts")),),
        ((False, ("Alive", "?k")), (False, ("Killed", "?k"))),
        ((True, ("Alive", "Anil")),),
    ]
    current = ((False, ("Likes", "John", "Peanuts")),)
    print("Negated query: ~Likes(John, Peanuts)")
    for step, clause in enumerate(clauses, 1):
        current = next(resolve_pair(current, clause), None)
        if current is None:
            print(f"No resolvent at step {step}.")
            return
        literals = [(("" if sign else "~") + term_text(atom)).replace("/L", "")
                    .replace("/R", "") for sign, atom in current]
        print(f"Resolvent {step}:", " OR ".join(literals) or "{} (empty clause)")
    print("Likes(John, Peanuts) proved:", current == ())


# PROGRAM 10
def alpha_beta(tree, maximizing=True, alpha=-inf, beta=inf, trace=None, path=()):
    if isinstance(tree, int):
        if trace is not None:
            trace["visited"].append((path, tree))
        return tree
    best = -inf if maximizing else inf
    for i, child in enumerate(tree):
        value = alpha_beta(child, not maximizing, alpha, beta, trace, path + (i,))
        if maximizing:
            best = max(best, value)
            alpha = max(alpha, best)
        else:
            best = min(best, value)
            beta = min(beta, best)
        if alpha >= beta:
            if trace is not None:
                trace["pruned"].extend(path + (j,) for j in range(i + 1, len(tree)))
            break
    return best


def program_10():
    tree = (((10, 9), (14, 18)), ((5, 4), (50, 3)))
    trace = {"visited": [], "pruned": []}
    value = alpha_beta(tree, trace=trace)
    print("Tree:", tree)
    print("Visited leaf values:", [v for _, v in trace["visited"]])
    print("Pruned subtree paths (zero-based):", trace["pruned"])
    print("Root minimax value:", value)


# SHARED DISPLAY AND COMMAND LINE
def show_grid(board, width):
    for i in range(0, len(board), width):
        print(" ".join(map(str, board[i:i + width])))


def show_puzzle_start():
    print("Start:")
    show_grid(tuple(tile or "." for tile in PUZZLE_START), 3)
    print("Goal:")
    show_grid(tuple(tile or "." for tile in PUZZLE_GOAL), 3)
    print("U/L/D/R give the blank tile's directions.")


def show_puzzle_result(name, actions, visits):
    print(f"{name}: {visits} visited states")
    if actions is None:
        print("  Goal not reached.")
    else:
        print(f"  {len(actions)} moves: {' '.join(actions)}")


def show_queens(board):
    print("Rows by column:", board)
    for row in range(len(board)):
        print(" ".join("Q" if queen == row else "." for queen in board))


def term_text(term):
    return f"{term[0]}({', '.join(map(str, term[1:]))})"


PROGRAMS = (program_1, program_2, program_3, program_4, program_5,
            program_6, program_7, program_8, program_9, program_10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", nargs="?", type=int, choices=range(1, 11))
    parser.add_argument("--play", action="store_true",
                        help="Play two-player Tic-Tac-Toe")
    args = parser.parse_args()
    if args.play:
        play_tic_tac_toe()
        return
    numbers = (args.program,) if args.program else range(1, 11)
    for number in numbers:
        print(f"Program {number}")
        PROGRAMS[number - 1]()
        print()


if __name__ == "__main__":
    main()
