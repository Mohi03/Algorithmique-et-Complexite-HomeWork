import time
import random
import copy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker


# ==========================================
# 1. BACKTRACKING ALGORITHM (SIMPLE RECURSION)
# ==========================================

def is_safe(board, row, col):
    # Check if a queen can be placed at board[col] = row
    for c in range(col):
        r = board[c]
        # Check same row or same diagonal
        if r == row or abs(r - row) == abs(c - col):
            return False
    return True

def do_backtrack(board, col, size):
    # If all columns have queens, we are done!
    if col >= size:
        return True
    
    # Try putting queen in each row of this column
    for row in range(size):
        if is_safe(board, row, col):
            board[col] = row
            if do_backtrack(board, col + 1, size):
                return True
            # If it didn't work, reset and backtrack
            board[col] = -1
            
    return False

def solve_backtrack(size):
    # Start with an empty board
    board = [-1] * size
    start = time.perf_counter()
    ok = do_backtrack(board, 0, size)
    time_taken = time.perf_counter() - start
    return time_taken, board if ok else None, ok


# ==========================================
# 2. GENETIC ALGORITHM (EVOLUTIONARY APPROACH)
# ==========================================

def count_clashes(item):
    # Count how many diagonal clashes exist
    size = len(item)
    clashes = 0
    for i in range(size):
        for j in range(i + 1, size):
            if abs(item[i] - item[j]) == abs(i - j):
                clashes += 1
    return clashes

def get_fitness(item):
    # Higher fitness means fewer clashes
    size = len(item)
    max_clashes = size * (size - 1) // 2
    clashes = count_clashes(item)
    score = max_clashes - clashes
    return score, clashes

def pick_parent(pop, scores):
    # Pick 3 random items and return the best one
    choices = random.sample(range(len(pop)), 3)
    best_idx = choices[0]
    for idx in choices:
        if scores[idx] > scores[best_idx]:
            best_idx = idx
    return copy.deepcopy(pop[best_idx])

def mix_parents(p1, p2):
    # Order crossover to combine two parents
    size = len(p1)
    a, b = sorted(random.sample(range(size), 2))
    
    child = [-1] * size
    # Copy middle chunk from parent 1
    for i in range(a, b + 1):
        child[i] = p1[i]
        
    # Fill remaining spots from parent 2
    p2_pos = (b + 1) % size
    child_pos = (b + 1) % size
    
    while -1 in child:
        val = p2[p2_pos]
        if val not in child:
            child[child_pos] = val
            child_pos = (child_pos + 1) % size
        p2_pos = (p2_pos + 1) % size
        
    return child

def mutate(item, chance=0.2):
    # Swap two positions randomly
    if random.random() < chance:
        pos1, pos2 = random.sample(range(len(item)), 2)
        item[pos1], item[pos2] = item[pos2], item[pos1]

def solve_ga(size, pop_size=100, max_gen=1500):
    start = time.perf_counter()
    
    # Make initial random population
    base = list(range(size))
    pop = []
    for _ in range(pop_size):
        temp = copy.deepcopy(base)
        random.shuffle(temp)
        pop.append(temp)
        
    best_item = None
    min_clashes = 999999
    
    for gen in range(max_gen):
        scores = []
        clash_list = []
        
        for item in pop:
            score, clashes = get_fitness(item)
            scores.append(score)
            clash_list.append(clashes)
            
        # Find best item in this generation
        best_idx = 0
        for i in range(pop_size):
            if scores[i] > scores[best_idx]:
                best_idx = i
                
        if clash_list[best_idx] < min_clashes:
            min_clashes = clash_list[best_idx]
            best_item = pop[best_idx]
            
        # If we found a perfect solution (0 clashes), stop early!
        if min_clashes == 0:
            time_taken = time.perf_counter() - start
            return time_taken, best_item, 0, True
            
        # Make next generation
        new_pop = [copy.deepcopy(best_item)]  # keep best item
        
        while len(new_pop) < pop_size:
            p1 = pick_parent(pop, scores)
            p2 = pick_parent(pop, scores)
            
            if random.random() < 0.8:
                child = mix_parents(p1, p2)
            else:
                child = copy.deepcopy(p1)
                
            mutate(child, 0.2)
            new_pop.append(child)
            
        pop = new_pop
        
    time_taken = time.perf_counter() - start
    return time_taken, best_item, min_clashes, (min_clashes == 0)


# ==========================================
# 3. RUN TESTS & DRAW CHART
# ==========================================

def run_tests():
    sizes = [4, 8, 10, 12, 14, 16, 18, 20]
    results = []
    
    print("=" * 50)
    print(f"{'N':<4} | {'Backtrack (s)':<18} | {'GA Time (s)':<18}")
    print("=" * 50)
    
    for n in sizes:
        t_bt, sol_bt, ok_bt = solve_backtrack(n)
        t_ga, sol_ga, clashes_ga, ok_ga = solve_ga(n)
        
        results.append({
            'size': n,
            'bt_time': t_bt,
            'ga_time': t_ga
        })
        
        print(f"{n:<4} | {t_bt:<18.6f} | {t_ga:<18.6f}")
        
    print("=" * 50)
    return results

def make_chart(results):
    fig, ax = plt.subplots(figsize=(8, 5))
    
    x_vals = [r['size'] for r in results]
    bt_times = [r['bt_time'] for r in results]
    ga_times = [r['ga_time'] for r in results]
    
    ax.plot(x_vals, bt_times, marker='o', linewidth=2.5, color='#d55e00', label='Backtracking')
    ax.plot(x_vals, ga_times, marker='s', linewidth=2.5, color='#0072b2', label='Genetic Algorithm')
    
    ax.set_yscale('log')
    ax.set_xlabel('Board Size N')
    ax.set_ylabel('Time in Seconds (log scale)')
    ax.set_title('Backtracking Runtime Explodes Exponentially While GA Remains Bounded\nExecution time scaling across identical problem instances N = 4 to 20', fontsize=11)
    
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y, _: f"{y:g} s"))
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(frameon=False)
    
    output_path = 'nqueens_benchmark.png'
    plt.savefig(output_path, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f"Chart saved as {output_path}")

if __name__ == '__main__':
    random.seed(42)
    test_res = run_tests()
    make_chart(test_res)
