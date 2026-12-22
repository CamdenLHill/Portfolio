# MEEN-672: Vertex Class
# 10_23_2026
# Camden L. Hill

class Vertex:
    def __init__(self,vertex_id,associated_line_type,enclosure_group,connectivity,coordinate):
        """
        The intersect point calculated by 3D Newton-Raphson (Cast down to 2D for this library)
        """
        self.id = vertex_id # V1,V8,etc...
        self.ltype = associated_line_type # either Continuous or Discrete
        self.enclosure_group = enclosure_group # self.bound_type = bound_type #  "Boundary" or "Interior" ("Boundary" dominates "Interior" classification (should handle later in case where shared with interior))
        self.connect = connectivity # line connectivity
        self.coord = coordinate
        self.u_dict = {} # takes line name and assigns vertex u_val