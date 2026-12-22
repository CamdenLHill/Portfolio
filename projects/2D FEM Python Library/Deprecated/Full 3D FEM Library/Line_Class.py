# MEEN-672: Line Class
# 10_23_2026
# Camden L. Hill

class Line:
    def __init__(self,line_id,line_type,connectivity,spline_obj,u_start,u_end,point_coords=[]):
        self.id = line_id # V1,V8,etc...
        self.ltype = line_type # either Continuous, Cross Discrete, or Edge Discrete
        self.connect = connectivity
        self.spline = spline_obj
        self.u_start = u_start
        self.u_end = u_end
        self.point_coords = point_coords # generated coords
