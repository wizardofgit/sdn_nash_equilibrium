import numpy as np
from visualization import plot_network_graph, plot_network_boxes, plot_network_left_right
import matplotlib.pyplot as plt
from sdn import MultiDomainNetwork, mura_algorithm

if __name__ == "__main__":
    # Example network:
    #
    #  - 4 links, 3 flows, 2 domains
    #
    #  Link 0: capacity 100, domain 0
    #  Link 1: capacity 80,  domain 0
    #  Link 2: capacity 70,  domain 1
    #  Link 3: capacity 60,  domain 1
    #
    #  Flows:
    #    r0: links [0, 2]
    #    r1: links [1, 2]
    #    r2: links [1, 3]

    C = np.array([100.0, 80.0, 70.0, 60.0])
    link_domain = np.array([0, 0, 1, 1])  # 0 or 1

    L = 4
    R = 3

    # Routing matrix A[l, r]
    A = np.zeros((L, R))
    # r0 uses link 0 and 2
    A[0, 0] = 1
    A[2, 0] = 1
    # r1 uses link 1 and 2
    A[1, 1] = 1
    A[2, 1] = 1
    # r2 uses link 1 and 3
    A[1, 2] = 1
    A[3, 2] = 1

    # Flow parameters
    T_min = np.array([10.0, 5.0, 5.0])  # QoS minimum rates
    w = np.array([1.0, 1.0, 1.0])       # equal weights
    beta = np.array([1.0, 1.0, 1.0])    # equal coefficients

    net = MultiDomainNetwork(C=C,
                             A=A,
                             link_domain=link_domain,
                             T_min=T_min,
                             w=w,
                             beta=beta)

    x_star, T_star = mura_algorithm(net, max_iters=30, tol=1e-4, verbose=True)

    print("\n=== Final results ===")
    print("Final allocation matrix x* (shape L x R):")
    print(x_star)
    print('-------------------------------------------')
    print("Final flow rates T*:")
    print(T_star)

    # Visualization

    # --- Heatmap: link–flow allocation matrix x* ---

    fig, ax = plt.subplots()

    # x_star has shape (L, R): rows = links, cols = flows
    im = ax.imshow(x_star)  # use default colormap

    # Label axes
    L, R = x_star.shape
    ax.set_xticks(range(R))
    ax.set_yticks(range(L))
    ax.set_xticklabels([f"flow {r}" for r in range(R)])
    ax.set_yticklabels([f"link {l}" for l in range(L)])

    ax.set_xlabel("Flows")
    ax.set_ylabel("Links")
    ax.set_title("Link–flow capacity allocation x*")

    plt.colorbar(im, ax=ax, label="allocated capacity")

    plt.tight_layout()
    plt.show()

    # --- Bar chart: final per-flow rates T* ---

    fig, ax = plt.subplots()

    ax.bar(range(len(T_star)), T_star)

    ax.set_xticks(range(len(T_star)))
    ax.set_xticklabels([f"flow {r}" for r in range(len(T_star))])

    ax.set_xlabel("Flows")
    ax.set_ylabel("End-to-end rate T_r")
    ax.set_title("Final per-flow rates T*")

    plt.tight_layout()
    plt.show()

    plot_network_graph(net, x_star, T_star)
    plot_network_boxes(net, x_star, T_star)
    plot_network_left_right(net, x_star, T_star)