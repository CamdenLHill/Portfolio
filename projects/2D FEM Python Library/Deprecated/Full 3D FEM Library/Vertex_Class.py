# MEEN-672: Vertex Class
# 10_23_2026
# Camden L. Hill

class Vertex:
    def __init__(self,vertex_id,associated_line_type,connectivity,coordinate):
        """
        The intersect point calculated by 3D Newton-Raphson
        """
        self.id = vertex_id # V1,V8,etc...
        self.ltype = associated_line_type # either Continuous or Discrete
        self.connect = connectivity
        self.coord = coordinate