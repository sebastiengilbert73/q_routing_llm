from node import Node
import random

class Network:
    def __init__(self, min_gain_threshold=0.001):
        self.nodes = {}
        self.min_gain_threshold = min_gain_threshold

    def add_node(self, node_id, epsilon=0.1, alpha=0.1):
        if node_id not in self.nodes:
            self.nodes[node_id] = Node(node_id, epsilon, alpha)
        return self.nodes[node_id]

    def add_edge(self, from_id, to_id, gain):
        if from_id in self.nodes and to_id in self.nodes:
            self.nodes[from_id].add_neighbor(to_id, gain)

    def send_probe(self, start_id, end_id, max_hops=50):
        """
        Simulates a single probe message from start_id to end_id.
        Returns the path taken and the total gain if successful, else None.
        """
        current_id = start_id
        path = [current_id]
        total_gain = 1.0
        
        visited = {current_id}

        for _ in range(max_hops):
            current_node = self.nodes[current_id]
            next_id = current_node.choose_next_hop(end_id)
            
            if next_id is None:
                # Dead end
                return None, 0.0, path
            
            # Update gain
            edge_gain = current_node.neighbors[next_id]
            total_gain *= edge_gain
            
            # Check threshold
            if total_gain < self.min_gain_threshold:
                return None, 0.0, path
            
            # Check loops (optional but good for efficiency)
            if next_id in visited:
                # Loop detected - in this simple version we kill the probe
                return None, 0.0, path
            
            path.append(next_id)
            visited.add(next_id)
            current_id = next_id
            
            if current_id == end_id:
                return path, total_gain, path

        return None, 0.0, path

    def backpropagate(self, path, total_gain, destination):
        """
        When a probe reaches the destination, propagate the ACK backwards.
        path is [start, ..., node_n, destination]
        """
        # We start from the node before the destination
        # The reward for the last hop (to destination) is just the edge gain
        # But we can simplify: each node updates its Q based on the actual 
        # cumulative gain it 'witnessed' from its jump to the end.
        
        # Example: Node A -> Node B -> Destination
        # path = [A, B, Dest]
        # Gain A->B = g1, Gain B->Dest = g2
        # total_gain = g1 * g2
        
        # At Dest: returns 1.0
        # At B: receives 1.0 from Dest. Reward for (B, Dest) = g2 * 1.0. Updates Q(B, Dest, g2).
        # At A: receives g2 from B. Reward for (A, B) = g1 * g2. Updates Q(A, B, g1*g2).
        
        accumulated_gain = 1.0  # Gain from 'current' node to destination
        
        # Iterate backwards from destination
        for i in range(len(path) - 2, -1, -1):
            current_id = path[i]
            next_id = path[i+1]
            current_node = self.nodes[current_id]
            
            # Edge gain from this node to the next in path
            edge_gain = current_node.neighbors[next_id]
            
            # Total gain from current node to destination
            reward = edge_gain * accumulated_gain
            
            # Update QTable
            current_node.update_q(destination, next_id, reward)
            
            # Update accumulated gain for the previous node in the path
            accumulated_gain = reward

    def train_step(self, start_id, end_id):
        path, gain, full_history = self.send_probe(start_id, end_id)
        if path:
            self.backpropagate(path, gain, end_id)
            return True, gain, path
        return False, 0.0, full_history

    def get_stats(self):
        # Placeholder for stats useful for LLM
        pass
