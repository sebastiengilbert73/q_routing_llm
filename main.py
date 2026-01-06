from network import Network
from llm_agent import LLMStrategist
import time
import random

def create_demo_network():
    net = Network()
    # Nodes 0 to 6
    for i in range(7):
        net.add_node(str(i), epsilon=0.1)
    
    # Edges (Node, Neighbor, Gain)
    # Target is Node 6
    
    # Path A: 0 -> 1 -> 2 -> 6 (G=0.7*0.7*0.7 = 0.343)
    net.add_edge("0", "1", 0.7)
    net.add_edge("1", "2", 0.7)
    net.add_edge("2", "6", 0.7)
    
    # Path B: 0 -> 3 -> 4 -> 5 -> 6 (G=0.9*0.9*0.9*0.9 = 0.656) - The Hidden Optimal
    net.add_edge("0", "3", 0.9)
    net.add_edge("3", "4", 0.9)
    net.add_edge("4", "5", 0.9)
    net.add_edge("5", "6", 0.9)
    
    # Path C: A bait path 0 -> 4 (G=0.1) - low gain but short
    net.add_edge("0", "4", 0.1)
    
    return net

def generate_report(net, start_node, end_node):
    report = f"Routing from {start_node} to {end_node}:\n"
    for node_id, node in net.nodes.items():
        if end_node in node.q_table:
            report += f"Node {node_id} Q-table for {end_node}: {dict(node.q_table[end_node])}\n"
        report += f"Node {node_id} Epsilon: {node.epsilon}\n"
    return report

def main():
    net = create_demo_network()
    strategist = LLMStrategist(model="gemma3:27b-it-qat") # Adjust model if needed
    
    start = "0"
    end = "6"
    
    print(f"Starting Q-Routing Simulation: {start} -> {end}")
    
    total_iterations = 1000
    llm_interval = 200
    
    success_count = 0
    total_gain_sum = 0
    
    for i in range(1, total_iterations + 1):
        success, gain, path = net.train_step(start, end)
        if success:
            success_count += 1
            total_gain_sum += gain
        
        if i % 100 == 0:
            avg_gain = total_gain_sum / success_count if success_count > 0 else 0
            print(f"Iteration {i}: Success Rate={success_count/100:.2f}, Avg Gain={avg_gain:.4f}")
            success_count = 0
            total_gain_sum = 0

        # LLM Intervention
        if i % llm_interval == 0:
            print("\n--- LLM Strategic Analysis ---")
            report = generate_report(net, start, end)
            intervention = strategist.analyze_network(report)
            
            if isinstance(intervention, dict):
                print(f"LLM Reasoning: {intervention.get('reasoning')}")
                for node_id, eps in intervention.get("epsilons", {}).items():
                    if node_id in net.nodes:
                        print(f"Action: Setting Epsilon of Node {node_id} to {eps}")
                        net.nodes[node_id].epsilon = eps
                
                for node_from, node_to in intervention.get("forced_explorations", []):
                    print(f"Action: Suggesting exploration from {node_from} to {node_to}")
                    # In this simple version, we just bump epsilon for that node 
                    # or could implement a 'forced next hop'
                    if node_from in net.nodes:
                        net.nodes[node_from].epsilon = 0.5 # Force more exploration
            else:
                print(intervention) # Error message
            print("------------------------------\n")

    # Final best path check (Exploitation only)
    print("\nTraining Complete. Final Best Path:")
    curr = start
    path = [curr]
    visited = {curr}
    while curr != end:
        node = net.nodes[curr]
        # Choose next hop with eps=0
        next_hop = node.choose_next_hop(end, exploration_override=0.0)
        if next_hop is None or next_hop in visited:
            print("Failed to find a deterministic path.")
            break
        path.append(next_hop)
        visited.add(next_hop)
        curr = next_hop
    
    if curr == end:
        print(f"Optimal Path found: {' -> '.join(path)}")
        # Calculate gain
        g = 1.0
        for i in range(len(path)-1):
            g *= net.nodes[path[i]].neighbors[path[i+1]]
        print(f"Path Gain: {g:.4f}")

if __name__ == "__main__":
    main()
