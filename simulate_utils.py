# Mark Zhao

import numpy as np
import copy
import random

def vcm(p, N=1000, D_init=None, return_parental_tree=False):
    """
    Simulate the Vertex Copy Model (VCM) as described in the paper.

    Parameters
    ----------
    p : float
        Copy probability used when inheriting each neighbor of the selected parent.
    N : int, default=1000
        Target number of nodes in the generated network.
    D_init : dict[int, set[int]] or None, default=None
        Initial undirected adjacency map. If None, start from three connected
        self-interacting nodes: ``{0: {0, 1, 2}, 1: {0, 1, 2}, 2: {0, 1, 2}}``.
    return_parental_tree : bool, default=False
        If True, also return a mapping from each new node to its selected parent.

    Returns
    -------
    dict[int, set[int]] or tuple[dict[int, set[int]], dict[int, int]]
        The simulated network adjacency map, optionally with parental tree.
    """
    if D_init is None:
        D = {0: set((0, 1, 2)), 1: set((0, 1, 2)), 2: set((0, 1, 2))}  # initial condition: 3 connected SI nodes
    else:
        D = copy.deepcopy(D_init)
    j = max(D.keys())
    parental_tree = {}
    while len(D) < N:
        j += 1
        i = random.choice(tuple(D.keys()))  # randomly select a node i
        D[j] = set()  # introduce a new node j
        parental_tree[j] = i
        for neighbor in D[i]:  # for each neighbor of i
            if np.random.rand() <= p:  # with prob p
                D[j].add(neighbor)  # connect j to neighbor
        for neighbor in D[j]:
            D[neighbor].add(j)  # connect neighbors of j to j
        if i in D[i]:  # if i is self-interacting
            if np.random.rand() <= p:  # with prob p
                D[j].add(j)  # have j self-interact
        if D[j].issubset({j}):  # if j is isolated (self-loop allowed)
            D.pop(j)  # remove j
            parental_tree.pop(j)
    if not return_parental_tree:
        return D
    else:
        return D, parental_tree

def vcm_ncp(p, N=1000, D_init=None, return_parental_tree=False):
    """
    Simulate a VCM variant with modified parent-child connection behavior.

    NCP variant (Never-Connect-to-Parent): a copied node never
    keeps a direct edge to its selected parent.
    """
    if D_init is None:
        D = {0: set((0, 1, 2)), 1: set((0, 1, 2)), 2: set((0, 1, 2))}  # initial condition: 3 connected SI nodes
    else:
        D = copy.deepcopy(D_init)
    j = max(D.keys())
    parental_tree = {}
    while len(D) < N:
        j += 1
        i = random.choice(tuple(D.keys()))  # randomly select a node i
        D[j] = set()  # introduce a new node j
        parental_tree[j] = i
        for neighbor in D[i]:  # for each neighbor of i
            if np.random.rand() <= p:  # with prob p
                D[j].add(neighbor)  # connect j to neighbor
        if i in D[j]:
            D[j].remove(i)  # remove i-j connection
        for neighbor in D[j]:
            D[neighbor].add(j)  # connect neighbors of j to j
        if i in D[i]:  # if i is self-interacting
            if np.random.rand() <= p:  # with prob p
                D[j].add(j)  # have j self-interact
        if D[j].issubset({j}):  # if j is isolated (self-loop allowed)
            D.pop(j)  # remove j
            parental_tree.pop(j)
    if not return_parental_tree:
        return D
    else:
        return D, parental_tree

def vcm_acp(p, N=1000, D_init=None, return_parental_tree=False):
    """
    Simulate a VCM variant with modified parent-child connection behavior.

    ACP variant (Always-Connect-to-Parent): each copied node
    is initialized with an edge to the selected parent.
    """
    if D_init is None:
        D = {0: set((0, 1, 2)), 1: set((0, 1, 2)), 2: set((0, 1, 2))}  # initial condition: 3 connected SI nodes
    else:
        D = copy.deepcopy(D_init)
    j = max(D.keys())
    parental_tree = {}
    while len(D) < N:
        j += 1
        i = random.choice(tuple(D.keys()))  # randomly select a node i
        D[j] = set((i,))  # introduce a new node j, connect j to i
        parental_tree[j] = i
        for neighbor in D[i]:  # for each neighbor of i
            if np.random.rand() <= p:  # with prob p
                D[j].add(neighbor)  # connect j to neighbor
        for neighbor in D[j]:
            D[neighbor].add(j)  # connect neighbors of j to j
        if i in D[i]:  # if i is self-interacting
            if np.random.rand() <= p:  # with prob p
                D[j].add(j)  # have j self-interact
    if not return_parental_tree:
        return D
    else:
        return D, parental_tree

def vcm_pcp(p, N=1000, D_init=None, return_parental_tree=False):
    """
    Simulate a VCM variant with modified parent-child connection behavior.

    PCP variant (Probabilistic-Connect-to-Parent): parent-child
    connection is sampled with probability ``p`` regardless of parent
    self-interaction status.
    """
    if D_init is None:
        D = {0: set((0, 1, 2)), 1: set((0, 1, 2)), 2: set((0, 1, 2))}  # initial condition: 3 connected SI nodes
    else:
        D = copy.deepcopy(D_init)
    j = max(D.keys())
    parental_tree = {}
    while len(D) < N:
        j += 1
        i = random.choice(tuple(D.keys()))  # randomly select a node i
        D[j] = set()  # introduce a new node j
        parental_tree[j] = i
        for neighbor in D[i]:  # for each neighbor of i
            if np.random.rand() <= p:  # with prob p
                D[j].add(neighbor)  # connect j to neighbor
        if i in D[j]:
            D[j].remove(i)  # remove i-j connection
        if np.random.rand() <= p:  # with prob p
            D[j].add(i)  # connect j to i
        for neighbor in D[j]:
            D[neighbor].add(j)  # connect neighbors of j to j
        if i in D[i]:  # if i is self-interacting
            if np.random.rand() <= p:  # with prob p
                D[j].add(j)  # have j self-interact
        if D[j].issubset({j}):  # if j is isolated (self-loop allowed)
            D.pop(j)  # remove j
            parental_tree.pop(j)
    if not return_parental_tree:
        return D
    else:
        return D, parental_tree
