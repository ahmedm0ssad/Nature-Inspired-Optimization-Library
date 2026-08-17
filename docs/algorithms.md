# Algorithm Theory and Background

This document provides detailed explanations of each nature-inspired optimization algorithm implemented in this project.

## Table of Contents
- [Hill Climbing](#1-hill-climbing)
- [Simulated Annealing](#2-simulated-annealing)
- [Tabu Search](#3-tabu-search)
- [Bat Algorithm](#4-bat-algorithm)
- [Cuckoo Search](#5-cuckoo-search)
- [Particle Swarm Optimization](#6-particle-swarm-optimization)
- [Grey Wolf Optimizer](#7-grey-wolf-optimizer)

---

## 1. Hill Climbing

### Overview
Hill Climbing is a local search algorithm that iteratively moves to the neighboring solution with the highest value (or lowest cost). It's called "hill climbing" because it moves towards increasing values.

### Algorithm Steps
1. Start with a random solution
2. Generate all neighboring solutions
3. Move to the best neighbor if it's better than current
4. Repeat until no better neighbor exists (local optimum)
5. Optionally, perform random restarts

### Pseudocode
```
function HillClimbing(search_space, evaluate_fn, max_iter, restarts):
    best_global = null
    best_global_score = 0
    
    for r in 1 to restarts:
        current = random_solution(search_space)
        current_score = evaluate_fn(current)
        
        for i in 1 to max_iter:
            neighbors = get_neighbors(current)
            best_neighbor = argmax(neighbors, key=evaluate_fn)
            
            if evaluate_fn(best_neighbor) > current_score:
                current = best_neighbor
                current_score = evaluate_fn(best_neighbor)
            else:
                break  # Local optimum reached
        
        if current_score > best_global_score:
            best_global = current
            best_global_score = current_score
    
    return best_global, best_global_score
```

### Advantages
- ✅ Simple to implement
- ✅ Fast convergence
- ✅ Low memory requirements
- ✅ Good for convex problems

### Disadvantages
- ❌ Easily trapped in local optima
- ❌ No backtracking mechanism
- ❌ Performance depends on initial solution
- ❌ Cannot escape plateaus

### Parameters
- `max_iter`: Maximum iterations per restart
- `restarts`: Number of random restarts

---

## 2. Simulated Annealing

### Overview
Inspired by the annealing process in metallurgy, where controlled cooling of materials affects their properties. The algorithm uses probabilistic acceptance to escape local optima.

### Key Concepts
- **Temperature (T)**: Controls acceptance probability
- **Cooling Schedule**: Gradual decrease in temperature
- **Acceptance Probability**: P(accept) = exp(-ΔE/T)

### Algorithm Steps
1. Start with initial solution and high temperature
2. Generate random neighbor
3. Accept if better, or accept with probability exp(-Δ/T) if worse
4. Decrease temperature (cooling)
5. Repeat until temperature is low or max iterations

### Pseudocode
```
function SimulatedAnnealing(initial, cost_fn, neighbor_fn, T, alpha, max_iter):
    current = initial
    current_cost = cost_fn(current)
    
    for i in 1 to max_iter:
        T = T * alpha  // Cool down
        neighbor = random_choice(neighbor_fn(current))
        neighbor_cost = cost_fn(neighbor)
        
        delta = neighbor_cost - current_cost
        
        if delta < 0 OR random() < exp(-delta / T):
            current = neighbor
            current_cost = neighbor_cost
    
    return current, current_cost
```

### Advantages
- ✅ Can escape local optima
- ✅ Proven convergence properties
- ✅ Simple probabilistic mechanism
- ✅ Works well for discrete problems

### Disadvantages
- ❌ Sensitive to cooling schedule
- ❌ Can be slow to converge
- ❌ Parameter tuning required
- ❌ No guarantee of global optimum in finite time

### Parameters
- `T`: Initial temperature (higher = more exploration)
- `alpha`: Cooling rate (0 < α < 1, typically 0.85-0.95)
- `max_iter`: Number of iterations

---

## 3. Tabu Search

### Overview
A memory-based metaheuristic that maintains a list of recently visited solutions (tabu list) to prevent cycling and encourage exploration.

### Key Components
- **Tabu List**: Short-term memory of forbidden moves
- **Tabu Tenure**: How long a move stays tabu
- **Aspiration Criteria**: Override tabu if solution is best so far
- **Neighborhood**: Set of reachable solutions

### Algorithm Steps
1. Start with initial solution
2. Generate neighborhood
3. Select best non-tabu move (or use aspiration)
4. Add move to tabu list
5. Remove oldest tabu after tenure expires
6. Repeat until stopping criterion

### Pseudocode
```
function TabuSearch(initial, evaluate_fn, max_iter, tabu_tenure):
    current = initial
    best = current
    tabu_list = deque(maxlen=tabu_tenure)
    
    for i in 1 to max_iter:
        neighbors = generate_neighbors(current)
        
        // Find best admissible move
        best_neighbor = null
        for neighbor in neighbors:
            if neighbor not in tabu_list:
                if best_neighbor is null OR evaluate_fn(neighbor) > evaluate_fn(best_neighbor):
                    best_neighbor = neighbor
            elif evaluate_fn(neighbor) > evaluate_fn(best):  // Aspiration
                best_neighbor = neighbor
        
        current = best_neighbor
        tabu_list.append(current)
        
        if evaluate_fn(current) > evaluate_fn(best):
            best = current
    
    return best
```

### Advantages
- ✅ Effective for discrete optimization
- ✅ Memory prevents cycling
- ✅ Aspiration criteria for flexibility
- ✅ Can explore non-monotonic paths

### Disadvantages
- ❌ Parameter sensitivity (tabu tenure)
- ❌ Memory overhead
- ❌ Neighborhood size affects performance
- ❌ May revisit regions indirectly

### Parameters
- `tabu_tenure`: Size of tabu list (typically 5-20)
- `neighborhood_size`: Number of neighbors to consider
- `aspiration`: Whether to use aspiration criteria

---

## 4. Bat Algorithm

### Overview
Inspired by echolocation behavior of microbats. Bats emit sound pulses and listen to echoes to detect and locate prey.

### Key Concepts
- **Frequency**: Controls velocity updates
- **Loudness**: Decreases as bat gets closer to prey
- **Pulse Rate**: Increases as bat gets closer
- **Local Search**: Random walk around best solution

### Algorithm Steps
1. Initialize bat population with random positions
2. For each bat:
   - Update frequency and velocity
   - Update position
   - Local search if random > pulse_rate
   - Accept if better and random < loudness
3. Decrease loudness, increase pulse rate
4. Repeat until convergence

### Pseudocode
```
function BatAlgorithm(search_space, evaluate_fn, n_bats, max_iter):
    bats = [random_bat() for _ in range(n_bats)]
    best_bat = argmax(bats, key=evaluate_fn)
    loudness = 0.5
    pulse_rate = 0.5
    
    for iter in 1 to max_iter:
        for bat in bats:
            // Update position
            bat.frequency = fmin + (fmax - fmin) * random()
            update_velocity(bat, best_bat)
            update_position(bat)
            
            // Local search
            if random() > pulse_rate:
                bat.position = random_walk(best_bat.position, loudness)
            
            // Accept new solution
            fitness = evaluate_fn(bat.position)
            if fitness > bat.fitness AND random() < loudness:
                bat.fitness = fitness
                if fitness > best_bat.fitness:
                    best_bat = bat
        
        loudness *= 0.9
        pulse_rate = min(1.0, pulse_rate * 1.1)
    
    return best_bat
```

### Advantages
- ✅ Fast convergence
- ✅ Balance exploration/exploitation automatically
- ✅ Population-based (parallel evaluation)
- ✅ Few parameters

### Disadvantages
- ❌ Multiple parameters to tune
- ❌ Can converge prematurely
- ❌ Computationally expensive (population-based)

### Parameters
- `n_bats`: Population size (typically 10-40)
- `loudness`: Initial loudness (0-1)
- `pulse_rate`: Initial pulse rate (0-1)
- `fmin`, `fmax`: Frequency range

---

## 5. Cuckoo Search

### Overview
Inspired by brood parasitism of cuckoo species. Cuckoos lay eggs in host nests, and if discovered, the host either throws eggs away or abandons the nest.

### Key Concepts
- **Lévy Flights**: Heavy-tailed random walks for efficient search
- **Discovery Rate (pa)**: Probability of alien egg detection
- **Nest Abandonment**: Replace worst solutions
- **Greedy Selection**: Only accept better solutions

### Lévy Flights
Lévy flights are random walks with step lengths drawn from a heavy-tailed probability distribution. This creates a pattern of local search with occasional long jumps.

### Algorithm Steps
1. Initialize nest population
2. Generate new cuckoo via Lévy flights
3. Place cuckoo in random nest, replace if better
4. Abandon worst nests with probability pa
5. Keep best nests
6. Repeat until convergence

### Pseudocode
```
function CuckooSearch(search_space, evaluate_fn, n_nests, pa, max_iter):
    nests = [random_nest() for _ in range(n_nests)]
    fitness = [evaluate_fn(nest) for nest in nests]
    best_nest = nests[argmax(fitness)]
    
    for iter in 1 to max_iter:
        // Generate new cuckoos
        for i in range(n_nests):
            new_nest = levy_flight(nests[i], best_nest)
            j = random_int(0, n_nests)
            
            if evaluate_fn(new_nest) > fitness[j]:
                nests[j] = new_nest
                fitness[j] = evaluate_fn(new_nest)
        
        // Abandon worst nests
        n_abandon = ceil(pa * n_nests)
        worst_indices = argsort(fitness)[:n_abandon]
        
        for idx in worst_indices:
            new_nest = random_nest()
            if evaluate_fn(new_nest) > fitness[idx]:
                nests[idx] = new_nest
                fitness[idx] = evaluate_fn(new_nest)
        
        best_nest = nests[argmax(fitness)]
    
    return best_nest
```

### Advantages
- ✅ Efficient global search with Lévy flights
- ✅ Few parameters to tune
- ✅ Good balance exploration/exploitation
- ✅ Works well for continuous optimization

### Disadvantages
- ❌ Can be computationally expensive
- ❌ Lévy flight implementation complexity
- ❌ May require many iterations

### Parameters
- `n_nests`: Population size (typically 10-25)
- `pa`: Discovery rate (typically 0.15-0.3)
- `Lambda`: Lévy distribution parameter (typically 1.5)

---

## 6. Particle Swarm Optimization (PSO)

### Overview
Inspired by social behavior of bird flocking and fish schooling. Particles move through search space influenced by their own experience and swarm's collective knowledge.

### Key Concepts
- **Particle Position**: Current solution
- **Particle Velocity**: Direction and speed of movement
- **Personal Best (pbest)**: Best position found by particle
- **Global Best (gbest)**: Best position found by any particle
- **Inertia Weight (w)**: Balance exploration/exploitation

### Algorithm Steps
1. Initialize particle swarm with random positions and velocities
2. Evaluate fitness of each particle
3. Update personal best and global best
4. Update velocities: v = w*v + c1*r1*(pbest-x) + c2*r2*(gbest-x)
5. Update positions: x = x + v
6. Repeat until convergence

### Pseudocode
```
function PSO(bounds, evaluate_fn, n_particles, max_iter, w, c1, c2):
    particles = [random_particle(bounds) for _ in range(n_particles)]
    gbest_pos = null
    gbest_score = inf
    
    for iter in 1 to max_iter:
        for particle in particles:
            score = evaluate_fn(particle.pos)
            
            // Update personal best
            if score < particle.best_score:
                particle.best_pos = particle.pos
                particle.best_score = score
            
            // Update global best
            if score < gbest_score:
                gbest_pos = particle.pos
                gbest_score = score
        
        // Update velocities and positions
        for particle in particles:
            for d in range(dimensions):
                r1, r2 = random(), random()
                cognitive = c1 * r1 * (particle.best_pos[d] - particle.pos[d])
                social = c2 * r2 * (gbest_pos[d] - particle.pos[d])
                
                particle.vel[d] = w * particle.vel[d] + cognitive + social
                particle.pos[d] = particle.pos[d] + particle.vel[d]
                particle.pos[d] = enforce_bounds(particle.pos[d], bounds[d])
    
    return gbest_pos, gbest_score
```

### Advantages
- ✅ Simple concept and implementation
- ✅ Effective for continuous optimization
- ✅ Few parameters to tune
- ✅ Population-based (parallel evaluation)
- ✅ Fast convergence

### Disadvantages
- ❌ Can converge prematurely
- ❌ May get trapped in local optima
- ❌ Sensitive to parameter settings
- ❌ Less effective for discrete problems

### Parameters
- `n_particles`: Swarm size (typically 20-50)
- `w`: Inertia weight (typically 0.4-0.9)
- `c1`: Cognitive parameter (typically 1.5-2.0)
- `c2`: Social parameter (typically 1.5-2.0)

---

## 7. Grey Wolf Optimizer (GWO)

### Overview
Grey Wolf Optimizer (GWO) is a swarm intelligence algorithm inspired by the social hierarchy and hunting behavior of grey wolves. Proposed by Mirjalili et al. in 2014, it mimics the leadership hierarchy and hunting mechanism of grey wolves in nature.

### Key Concepts
- **Social Hierarchy**: 
  - **Alpha (α)**: Leader, best solution
  - **Beta (β)**: Second best, assists alpha
  - **Delta (δ)**: Third best, subordinate
  - **Omega (ω)**: Remaining wolves
- **Encircling Prey**: Wolves surround prey during hunting
- **Hunting**: Position updates guided by top 3 wolves (α, β, δ)
- **Attacking Prey**: Exploitation phase when wolves converge

### Algorithm Steps
1. Initialize wolf pack with random positions
2. Evaluate fitness and identify α, β, δ wolves
3. For each iteration:
   - Update positions based on α, β, δ
   - Calculate distance vectors using coefficients A and C
   - Update coefficient 'a' (linearly decreases from 2 to 0)
   - Re-evaluate fitness and update hierarchy
4. Return position of alpha wolf (best solution)

### Pseudocode
```
function GreyWolfOptimizer(search_space, evaluate_fn, n_wolves, max_iter):
    // Initialize
    wolves = [random_position(search_space) for _ in 1 to n_wolves]
    alpha, beta, delta = find_top_3(wolves)
    
    for t in 1 to max_iter:
        a = 2 - t * (2 / max_iter)  // Linearly decrease from 2 to 0
        
        for each wolf in wolves:
            // Update position based on alpha, beta, delta
            for each dimension d:
                r1, r2 = random(0, 1), random(0, 1)
                
                A1 = 2 * a * r1 - a
                C1 = 2 * r2
                D_alpha = |C1 * alpha[d] - wolf[d]|
                X1 = alpha[d] - A1 * D_alpha
                
                // Similar calculations for beta and delta
                A2 = 2 * a * random(0, 1) - a
                C2 = 2 * random(0, 1)
                D_beta = |C2 * beta[d] - wolf[d]|
                X2 = beta[d] - A2 * D_beta
                
                A3 = 2 * a * random(0, 1) - a
                C3 = 2 * random(0, 1)
                D_delta = |C3 * delta[d] - wolf[d]|
                X3 = delta[d] - A3 * D_delta
                
                // Average the three positions
                wolf[d] = (X1 + X2 + X3) / 3
        
        // Evaluate and update hierarchy
        evaluate_all(wolves)
        alpha, beta, delta = find_top_3(wolves)
    
    return alpha
```

### Mathematical Formulation

**Distance Calculation:**
```
D⃗ = |C⃗ · X⃗ₚ(t) - X⃗(t)|
```

**Position Update:**
```
X⃗(t+1) = X⃗ₚ(t) - A⃗ · D⃗
```

**Coefficients:**
```
A⃗ = 2a⃗ · r⃗₁ - a⃗
C⃗ = 2 · r⃗₂
a⃗ = 2 - t · (2/max_iter)
```

Where:
- `X⃗ₚ`: Position of prey (alpha, beta, or delta)
- `X⃗`: Position of current wolf
- `r⃗₁, r⃗₂`: Random vectors in [0,1]
- `a⃗`: Linearly decreases from 2 to 0

**Final Position Update:**
```
X⃗(t+1) = (X⃗₁ + X⃗₂ + X⃗₃) / 3
```

Where X⃗₁, X⃗₂, X⃗₃ are positions calculated using alpha, beta, and delta respectively.

### Advantages
- ✅ Fast convergence rate
- ✅ Few parameters to tune
- ✅ Balance between exploration and exploitation
- ✅ Effective for both continuous and discrete problems
- ✅ Simple implementation
- ✅ Strong global search capability

### Disadvantages
- ❌ Can be sensitive to initial population
- ❌ May converge prematurely on complex landscapes
- ❌ Performance depends on hierarchy update frequency
- ❌ Less effective with very high-dimensional problems

### Parameters
- `n_wolves`: Population size (typically 10-30)
- `max_iter`: Maximum number of iterations
- `a_max`: Initial value of coefficient 'a' (default: 2.0)

### Exploration vs Exploitation
- **Exploration**: When |A| > 1, wolves diverge to explore search space
- **Exploitation**: When |A| < 1, wolves converge around prey
- The linearly decreasing 'a' parameter ensures smooth transition from exploration (early iterations) to exploitation (late iterations)

### Applications
- Neural network training
- Feature selection
- Engineering design optimization
- Scheduling problems
- Hyperparameter tuning

---

## Comparison Summary

| Algorithm | Type | Search | Memory | Convergence | Parameters | Best For |
|-----------|------|--------|--------|-------------|------------|----------|
| Hill Climbing | Local | Greedy | None | Fast | Few | Simple problems |
| Simulated Annealing | Probabilistic | Stochastic | None | Slow | Few | Discrete optimization |
| Tabu Search | Memory-based | Neighborhood | Short-term | Medium | Medium | Discrete, structured |
| Bat Algorithm | Swarm | Population | None | Fast | Many | Mixed problems |
| Cuckoo Search | Population | Lévy flights | None | Medium | Few | Continuous optimization |
| PSO | Swarm | Population | Particle memory | Fast | Few | Continuous optimization |
| Grey Wolf | Swarm | Hierarchical | Pack hierarchy | Fast | Few | Mixed optimization |

---

## References

1. **Hill Climbing**: Russell, S., & Norvig, P. (2010). Artificial Intelligence: A Modern Approach.
2. **Simulated Annealing**: Kirkpatrick, S., Gelatt, C. D., & Vecchi, M. P. (1983). Optimization by simulated annealing.
3. **Tabu Search**: Glover, F. (1986). Future paths for integer programming and links to artificial intelligence.
4. **Bat Algorithm**: Yang, X. S. (2010). A new metaheuristic bat-inspired algorithm.
5. **Cuckoo Search**: Yang, X. S., & Deb, S. (2009). Cuckoo search via Lévy flights.
6. **PSO**: Kennedy, J., & Eberhart, R. (1995). Particle swarm optimization.
7. **Grey Wolf Optimizer**: Mirjalili, S., Mirjalili, S. M., & Lewis, A. (2014). Grey wolf optimizer. Advances in engineering software, 69, 46-61.
