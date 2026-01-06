import random
from collections import defaultdict

class Node:
    def __init__(self, node_id, epsilon=0.1, alpha=0.1):
        self.node_id = node_id
        self.epsilon = epsilon
        self.alpha = alpha
        # Q[destination][neighbor] = estimated gain
        self.q_table = defaultdict(lambda: defaultdict(float))
        self.neighbors = {}  # neighbor_id -> gain_to_neighbor

    def add_neighbor(self, neighbor_id, gain):
        self.neighbors[neighbor_id] = gain

    def choose_next_hop(self, destination, exploration_override=None):
        """
        Choose the next node to send the message to.
        Returns neighbor_id.
        """
        if not self.neighbors:
            return None

        eps = exploration_override if exploration_override is not None else self.epsilon

        # Exploration
        if random.random() < eps:
            return random.choice(list(self.neighbors.keys()))

        # Exploitation
        best_neighbor = None
        max_q = -1.0
        
        # If we have no info for this destination, pick random
        if destination not in self.q_table or not self.q_table[destination]:
            return random.choice(list(self.neighbors.keys()))

        # Find neighbor with highest Q-value for the destination
        for neighbor_id in self.neighbors:
            q_val = self.q_table[destination].get(neighbor_id, 0.0)
            if q_val > max_q:
                max_q = q_val
                best_neighbor = neighbor_id
        
        return best_neighbor

    def update_q(self, destination, neighbor_id, received_gain):
        """
        Update Q-value based on the formula:
        Q(i,j) = (1-alpha) * Q(i,j) + alpha * (received_gain)
        where received_gain is G_{i->j} * max_k Q(j,k) passed back in ACK.
        """
        current_q = self.q_table[destination][neighbor_id]
        self.q_table[destination][neighbor_id] = (1 - self.alpha) * current_q + self.alpha * received_gain

    def get_best_q(self, destination):
        """Returns the maximum Q value for a given destination among all neighbors."""
        if destination == self.node_id:
            return 1.0 # Base case: we are the destination
        if destination not in self.q_table or not self.q_table[destination]:
            return 0.0
        return max(self.q_table[destination].values(), default=0.0)

    def __repr__(self):
        return f"Node({self.node_id})"
