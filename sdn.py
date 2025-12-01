"""
Implementation of the Multi-domain Utility-based Rate Allocation Algorithm (MURA)
from:

D. Gasior, "Nash Equilibrium of Capacity Allocation Game for Autonomic Multi-domain
Software Defined Networks", ISAT 2018, Springer.

This code:
- Models a multi-domain SDN with links, flows and routing matrix a_{l,r}
- Implements Algorithm 1 (MURA) using cvxpy to solve the in-domain convex problems
- Provides a small example network at the bottom.
"""

import numpy as np
import cvxpy as cp
from visualization import plot_network_graph, plot_network_boxes, plot_network_left_right

class MultiDomainNetwork:
    """
    Representation of a multi-domain SDN for the capacity allocation game.

    Attributes
    ----------
    L : int
        Number of links.
    R : int
        Number of flows.
    D : int
        Number of domains.
    C : np.ndarray, shape (L,)
        Link capacities C_l.
    A : np.ndarray, shape (L, R)
        Routing matrix: A[l, r] = 1 if flow r uses link l, else 0.
    link_domain : np.ndarray, shape (L,)
        Domain index for each link l in {0,...,D-1}.
    T_min : np.ndarray, shape (R,)
        Minimum rate (QoS requirement) for each flow r.
    w : np.ndarray, shape (R,)
        Priority/weight for each flow r in the utility function.
    beta : np.ndarray, shape (R,)
        Additional coefficient for each flow r in the payoff; usually all 1.
    """

    def __init__(self, C, A, link_domain, T_min, w=None, beta=None):
        self.C = np.asarray(C, dtype=float)
        self.A = np.asarray(A, dtype=float)
        self.link_domain = np.asarray(link_domain, dtype=int)

        self.L, self.R = self.A.shape
        self.D = int(np.max(self.link_domain)) + 1

        self.T_min = np.asarray(T_min, dtype=float)
        if w is None:
            w = np.ones(self.R, dtype=float)
        if beta is None:
            beta = np.ones(self.R, dtype=float)
        self.w = np.asarray(w, dtype=float)
        self.beta = np.asarray(beta, dtype=float)

        # Basic sanity checks
        assert self.C.shape[0] == self.L
        assert self.link_domain.shape[0] == self.L
        assert self.T_min.shape[0] == self.R
        assert self.w.shape[0] == self.R
        assert self.beta.shape[0] == self.R

    def flows_in_domain(self, d):
        """
        Return indices of flows that traverse at least one link in domain d.
        """
        mask_links = (self.link_domain == d)
        # A[mask_links, :] -> subset of rows, any nonzero column means flow uses this domain
        uses_domain = np.any(self.A[mask_links, :] > 0, axis=0)
        return np.where(uses_domain)[0]

    def links_in_domain(self, d):
        """
        Return indices of links that belong to domain d.
        """
        return np.where(self.link_domain == d)[0]


def in_domain_optimization(network: MultiDomainNetwork, d: int, T_max: np.ndarray):
    """
    Solve the In-domain Capacity Allocation Problem (equation (2) in the paper)
    for a given domain d, with given upper bounds T_max[r].

    We model:

    Variables:
        x_lr for domain links l and flows r using those links
        T_r_d for flows r that traverse domain d

    Constraints:
        - For each link l in domain d:
            sum_r A[l,r] * x_lr <= C_l
        - For each (l,r) with A[l,r] = 1 and l in domain d:
            x_lr >= T_r_d
        - For each r in flows_d:
            T_min[r] <= T_r_d <= T_max[r]

    Objective:
        max sum_{r in flows_d} beta[r] * w[r] * log(T_r_d)

    Returns
    -------
    x_local : np.ndarray, shape (L, R)
        Allocation matrix for domain d (0 for links not in d).
    """

    L, R = network.L, network.R
    A = network.A
    C = network.C
    T_min = network.T_min
    w = network.w
    beta = network.beta

    flows_d = network.flows_in_domain(d)
    links_d = network.links_in_domain(d)

    # If no flows in this domain, allocation is zero
    if flows_d.size == 0:
        return np.zeros((L, R))

    # Decision variables:
    # x_lr only for links in this domain and flows that use those links.
    x = cp.Variable((L, R), nonneg=True)  # We'll constrain to 0 for non-domain links.

    # Per-flow rates local to this domain
    T_d = cp.Variable(R, nonneg=True)

    constraints = []

    # 1) Capacity constraints on each link in domain d
    for l in links_d:
        involved_flows = np.where(A[l, :] > 0)[0]
        if involved_flows.size == 0:
            continue
        constraints.append(cp.sum(cp.multiply(A[l, involved_flows], x[l, involved_flows])) <= C[l])

    # 2) T_min and T_max bounds for flows that traverse domain d
    for r in flows_d:
        constraints.append(T_d[r] >= T_min[r])
        constraints.append(T_d[r] <= T_max[r])

    # 3) x_lr >= T_r_d for any (l,r) where A[l,r] = 1 and l in domain d
    for l in links_d:
        for r in range(R):
            if A[l, r] > 0:
                constraints.append(x[l, r] >= T_d[r])

    # 4) For flows not in this domain, force T_d[r] to 0 (not used here)
    all_flows = np.arange(R)
    other_flows = np.setdiff1d(all_flows, flows_d)
    for r in other_flows:
        constraints.append(T_d[r] == 0)

    # 5) For links not in this domain, force x[l,:] to 0
    other_links = np.setdiff1d(np.arange(L), links_d)
    for l in other_links:
        constraints.append(x[l, :] == 0)

    # Objective: sum_{r in flows_d} beta[r] * w[r] * log(T_d[r])
    # We add a small epsilon inside log to avoid log(0) issues during early iterations,
    # but T_d[r] should be >= T_min[r] > 0 in a proper instance.
    eps = 1e-9
    objective_expr = 0
    for r in flows_d:
        objective_expr += beta[r] * w[r] * cp.log(T_d[r] + eps)

    problem = cp.Problem(cp.Maximize(objective_expr), constraints)
    problem.solve(solver=cp.SCS, verbose=False)

    if problem.status not in ["optimal", "optimal_inaccurate"]:
        raise RuntimeError(f"Domain {d}: optimization did not converge. Status: {problem.status}")

    return x.value


def mura_algorithm(network: MultiDomainNetwork,
                   max_iters: int = 50,
                   tol: float = 1e-4,
                   verbose: bool = True):
    """
    Implementation of Algorithm 1 (MURA) for the whole multi-domain network.

    Steps (high-level):
    1. Initialize T_max[r] with sufficiently large values (>= link capacities).
    2. Repeat:
       a) For each domain d, solve its in-domain optimization and collect x_d.
       b) Combine x_d to global x.
       c) Compute new flow rates T[r] = min_{l: A[l,r] == 1} x[l,r]
       d) If ||T - T_max|| is below tolerance -> stop (Nash equilibrium reached).
       e) Else update T_max <- T and continue.

    Returns
    -------
    x_final : np.ndarray, shape (L, R)
        Final allocation matrix at Nash equilibrium.
    T_final : np.ndarray, shape (R,)
        Final flow rates.
    """

    L, R, D = network.L, network.R, network.D
    A = network.A

    # 1. Initialize T_max: large finite upper bounds
    #   We can set T_max[r] = sum of capacities on route of flow r, which is certainly >= equilibrium.
    T_max = np.zeros(R)
    for r in range(R):
        route_links = np.where(A[:, r] > 0)[0]
        if route_links.size == 0:
            T_max[r] = 0.0
        else:
            T_max[r] = np.sum(network.C[route_links])

    if verbose:
        print("Initial T_max:", T_max)

    for it in range(max_iters):
        if verbose:
            print(f"\n=== MURA iteration {it + 1} ===")

        # 2a. Solve in-domain problems independently
        x_global = np.zeros((L, R))
        for d in range(D):
            x_d = in_domain_optimization(network, d, T_max)
            x_global += x_d  # domains own disjoint sets of links, so this is safe

        # 2c. Compute new T based on current allocations
        T_new = np.zeros(R)
        for r in range(R):
            route_links = np.where(A[:, r] > 0)[0]
            if route_links.size == 0:
                T_new[r] = 0.0
            else:
                # T_r = min_{l in route(r)} x[l,r]
                T_new[r] = np.min(x_global[route_links, r])

        if verbose:
            print("New T:", T_new)

        # 2d. Check convergence: if T_new is basically equal to T_max
        diff = np.max(np.abs(T_new - T_max))
        if verbose:
            print("Max change in T:", diff)
        if diff < tol:
            if verbose:
                print("Converged to Nash equilibrium (within tolerance).")
            return x_global, T_new

        # 2e. Update T_max and repeat
        T_max = T_new.copy()

    if verbose:
        print("Reached maximum iterations without full convergence.")
    return x_global, T_max
