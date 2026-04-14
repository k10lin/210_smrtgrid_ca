class Treenode:
    def __init__(self, feature="",feature_grp="",hypothesis="", node_type="",parent=None):

        self.feature = feature
        self.feature_grp = feature_grp
        self.hypothesis = hypothesis
        self.parent = parent
        self.node_type = node_type
        self.children = []

        #reasoning metadata
        self.evidence = {}
        self.record = {
            "features": set(),
            "derived_features": set(),
            "feature_groups": set(),
            "operators": set(),
            "applied_operators": []
        }
        self.depth = 0
        self.terminal = False

    def add_child(self, child):
        self.children.append(child)

    def __repr__(self):
        return (
        f"Treenode(\n"
        f"  feature={self.feature!r}\n"
        f"  feature_grp={self.feature_grp!r}\n"
        f"  node_type={self.node_type!r}\n"
        f"  depth={self.depth}\n"
        f"  terminal={self.terminal}\n"
        f"  record={{\n"
        f"    features={self.record['features']}\n"
        f"    derived_features={self.record.get('derived_features', set())}\n"
        f"    feature_groups={self.record['feature_groups']}\n"
        f"    operators={self.record['operators']}\n"
        f"    applied_operators={self.record.get('applied_operators', [])}\n"
        f"  }}\n"
        f"  evidence={self.evidence}\n"
        f"  children={[c.feature for c in self.children]}\n"
        f"  parent={self.parent.feature if self.parent and self.parent.feature else None}\n"        
        f")"
    )