class GraphBuilderAgent:
    def __init__(self):
        pass

    def init_graph_workflow(self):
        def node(state):
            self.identify_variable_types()
            self.determine_chart_types()
            self.plot_variables()
            self.evaluate_graph()
            return {}
        return node

    def identify_variable_types(self):
        pass
    def determine_chart_types(self):
        pass
    def plot_variables(self):
        pass
    def evaluate_graph(self):
        pass

