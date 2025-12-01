import matplotlib.pyplot as plt
import networkx as nx
import matplotlib.patches as patches
import numpy as np

def plot_network_graph(network, x_star, T_star):
    G = nx.DiGraph()

    # Create domain nodes
    domain_nodes = [f"Domain {d}" for d in range(network.D)]
    for dn in domain_nodes:
        G.add_node(dn, color="lightgray", size=1500)

    # Create link nodes inside domains
    link_nodes = []
    for l in range(network.L):
        dn = f"Domain {network.link_domain[l]}"
        ln = f"Link {l}\nC={network.C[l]}"
        link_nodes.append(ln)
        G.add_node(ln, color="skyblue", size=1200)
        G.add_edge(dn, ln)

    # Create flow nodes
    flow_nodes = []
    for r in range(network.R):
        fn = f"Flow {r}\nT={T_star[r]:.2f}"
        flow_nodes.append(fn)
        G.add_node(fn, color="lightgreen", size=1200)

    # Add edges link → flow with capacity allocation
    for l in range(network.L):
        for r in range(network.R):
            if network.A[l, r] > 0:
                ln = f"Link {l}\nC={network.C[l]}"
                fn = f"Flow {r}\nT={T_star[r]:.2f}"
                cap = x_star[l, r]
                G.add_edge(ln, fn, weight=cap, label=f"x[{l},{r}]={cap:.2f}")

    # Draw graph
    pos = nx.spring_layout(G, seed=42, k=1.5)

    node_colors = [G.nodes[n].get("color", "white") for n in G.nodes]
    node_sizes = [G.nodes[n].get("size", 800) for n in G.nodes]

    plt.figure(figsize=(14, 10))

    nx.draw_networkx(
        G,
        pos,
        node_color=node_colors,
        node_size=node_sizes,
        font_size=9,
        font_weight="bold",
    )

    # Draw edge labels
    edge_labels = nx.get_edge_attributes(G, "label")
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=8)

    plt.title("Multi-domain Allocation Graph (Domains → Links → Flows)")
    plt.axis("off")
    plt.tight_layout()
    plt.show()

def plot_network_boxes(network, x_star, T_star):
    """
    Domains as shaded boxes:
    - Each domain is a rectangle.
    - Links are points inside each domain box.
    - Flows are nodes below all domains.
    """

    L, R = network.L, network.R
    D = network.D
    A = network.A

    fig, ax = plt.subplots(figsize=(10, 6))

    # Basic layout parameters
    domain_width = 1.5
    domain_height = 2.0
    domain_spacing = 0.5
    base_x = 0.0
    base_y = 2.0  # vertical position of domain boxes

    # Store link positions for drawing flow edges
    link_positions = {}
    flow_positions = {}

    # 1) Draw domain boxes and links inside
    for d in range(D):
        # x position of this domain box
        x0 = base_x + d * (domain_width + domain_spacing)
        y0 = base_y

        # Draw the rectangle representing the domain
        rect = patches.FancyBboxPatch(
            (x0, y0),
            domain_width,
            domain_height,
            boxstyle="round,pad=0.1",
            linewidth=1.5,
            edgecolor="black",
            facecolor="lightgray",
            alpha=0.4,
        )
        ax.add_patch(rect)
        ax.text(
            x0 + domain_width / 2,
            y0 + domain_height - 0.15,
            f"Domain {d}",
            ha="center",
            va="top",
            fontsize=10,
            fontweight="bold",
        )

        # Links belonging to this domain, distributed vertically inside the box
        links_d = network.links_in_domain(d)
        if len(links_d) > 0:
            # spacing for link nodes inside
            step = domain_height / (len(links_d) + 1)
            for i, l in enumerate(links_d):
                lx = x0 + domain_width / 2
                ly = y0 + domain_height - (i + 1) * step
                link_positions[l] = (lx, ly)
                ax.plot(lx, ly, "o", color="tab:blue")
                ax.text(
                    lx,
                    ly + 0.06,
                    f"Link {l}\nC={network.C[l]:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

    # 2) Place flows below all domains in a horizontal line
    total_domain_width = D * domain_width + (D - 1) * domain_spacing
    flows_base_y = 0.3

    for r in range(R):
        # x position of flow r: spread evenly under the domain region
        fx = base_x + (r + 0.5) * (total_domain_width / R)
        fy = flows_base_y
        flow_positions[r] = (fx, fy)
        ax.plot(fx, fy, "s", color="tab:green")
        ax.text(
            fx,
            fy - 0.08,
            f"Flow {r}\nT={T_star[r]:.2f}",
            ha="center",
            va="top",
            fontsize=8,
        )

    # 3) Draw edges from links to flows, labelled with x[l, r]
    for l in range(L):
        for r in range(R):
            if A[l, r] > 0:
                (lx, ly) = link_positions[l]
                (fx, fy) = flow_positions[r]
                # draw line
                ax.plot([lx, fx], [ly, fy], "-", color="tab:gray", linewidth=1.0, alpha=0.7)
                # edge label (midpoint)
                mx, my = (lx + fx) / 2, (ly + fy) / 2
                ax.text(
                    mx,
                    my,
                    f"x[{l},{r}]={x_star[l, r]:.1f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="black",
                )

    ax.set_xlim(-0.5, base_x + total_domain_width + 0.5)
    ax.set_ylim(0.0, base_y + domain_height + 0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Multi-domain SDN: Domains as Shaded Boxes", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.show()

def plot_network_left_right(network, x_star, T_star):
    """
    Domains separated left–right:
    - Links of domain 0 on the left, domain 1 on the right, etc.
    - Flows in a horizontal row below.
    """

    L, R = network.L, network.R
    D = network.D
    A = network.A

    fig, ax = plt.subplots(figsize=(10, 6))

    # Positions of link nodes: each domain gets a vertical column
    link_positions = {}
    flow_positions = {}

    # choose x positions for each domain column
    # e.g. for D=2 -> [-1, +1]
    domain_x_positions = np.linspace(-2, 2, D)

    link_y_top = 3.0
    link_y_spacing = 0.4

    # 1) Place links in columns by domain
    for d in range(D):
        x_col = domain_x_positions[d]
        links_d = network.links_in_domain(d)
        if len(links_d) == 0:
            continue
        # center them around link_y_top
        total_height = (len(links_d) - 1) * link_y_spacing
        y_start = link_y_top - total_height / 2

        ax.text(
            x_col,
            link_y_top + 0.5,
            f"Domain {d}",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )

        for i, l in enumerate(links_d):
            ly = y_start + i * link_y_spacing
            link_positions[l] = (x_col, ly)
            ax.plot(x_col, ly, "o", color="tab:blue")
            ax.text(
                x_col,
                ly + 0.15,
                f"Link {l}\nC={network.C[l]:.0f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    # 2) Place flows in a horizontal row below
    flow_y = 0.5
    xs = np.linspace(-2, 2, R)
    for r in range(R):
        fx = xs[r]
        fy = flow_y
        flow_positions[r] = (fx, fy)
        ax.plot(fx, fy, "s", color="tab:green")
        ax.text(
            fx,
            fy - 0.15,
            f"Flow {r}\nT={T_star[r]:.2f}",
            ha="center",
            va="top",
            fontsize=8,
        )

    # 3) Draw edges from links to flows
    for l in range(L):
        for r in range(R):
            if A[l, r] > 0:
                (lx, ly) = link_positions[l]
                (fx, fy) = flow_positions[r]
                ax.plot([lx, fx], [ly, fy], "-", color="tab:gray", linewidth=1.0, alpha=0.7)

                mx, my = (lx + fx) / 2, (ly + fy) / 2
                ax.text(
                    mx,
                    my,
                    f"x[{l},{r}]={x_star[l, r]:.1f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                )

    ax.set_xlim(-2.5, 2.5)
    ax.set_ylim(0.0, 3.8)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("Multi-domain SDN: Left–Right Domain Separation", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.show()