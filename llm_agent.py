import requests
import json

class LLMStrategist:
    def __init__(self, model="llama3", base_url="http://127.0.0.1:11434"):
        self.model = model
        self.base_url = base_url

    def analyze_network(self, network_report):
        """
        Sends a report of the network's current state to Ollama and gets suggestions.
        """
        prompt = f"""
        You are an expert Network Maintenance AI. You are helping a Q-Routing simulation converge faster to the optimal path.
        The goal is to maximize the cumulative gain G_total = g1 * g2 * ... * gn.
        
        Current network state report:
        {network_report}
        
        Analyze the situation. If a node seems to be stuck in a local optimum (e.g., high traffic but low total gain compared to theoretical potential), suggest an adjustment.
        
        Rules for intervention:
        1. You can suggest a new Epsilon (exploration rate) for specific nodes. (e.g., "SET EPSILON node_id=0.4")
        2. You can suggest 'pinning' a probe to explore a specific neighbor. (e.g., "EXPLORE node_id -> neighbor_id")
        3. Provide a brief narrative reasoning for your suggestions.
        
        Return your intervention in the following format:
        REASONING: [Your explanation]
        ACTIONS:
        - SET EPSILON [node_id]=[value]
        - EXPLORE [node_id] -> [neighbor_id]
        """
        
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False
        }
        
        try:
            response = requests.post(f"{self.base_url}/api/generate", json=payload)
            if response.status_code == 200:
                result = response.json().get("response", "")
                return self._parse_response(result)
            else:
                return f"Error: Ollama returned status {response.status_code} - {response.text}"
        except Exception as e:
            return f"Error connecting to Ollama: {str(e)}"

    def _parse_response(self, text):
        """
        Simple parser for the LLM output.
        Returns a dictionary with actions.
        """
        interventions = {
            "reasoning": "",
            "epsilons": {}, # node_id -> value
            "forced_explorations": [] # (node_id, neighbor_id)
        }
        
        lines = text.split('\n')
        curr_section = None
        
        for line in lines:
            if "REASONING:" in line:
                interventions["reasoning"] = line.split("REASONING:")[1].strip()
                curr_section = "reasoning"
            elif "ACTIONS:" in line:
                curr_section = "actions"
            elif curr_section == "actions" and "SET EPSILON" in line:
                try:
                    parts = line.split("SET EPSILON")[1].strip().split('=')
                    node_id = parts[0].strip()
                    value = float(parts[1].strip())
                    interventions["epsilons"][node_id] = value
                except:
                    pass
            elif curr_section == "actions" and "EXPLORE" in line:
                try:
                    parts = line.split("EXPLORE")[1].strip().split('->')
                    node_from = parts[0].strip()
                    node_to = parts[1].strip()
                    interventions["forced_explorations"].append((node_from, node_to))
                except:
                    pass
            elif curr_section == "reasoning":
                interventions["reasoning"] += " " + line.strip()

        return interventions
