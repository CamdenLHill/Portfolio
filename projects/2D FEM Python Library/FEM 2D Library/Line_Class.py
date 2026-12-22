# MEEN-672: Line Class
# 10_27_2026
# Camden L. Hill

from sympy import diff,symbols,simplify

class Line:
    def __init__(self,line_id,used_symbols,line_equation,enclosure_group,line_type=None,spline_obj=None,u_start=None,u_end=None,point_coords=None):
        self.id = line_id # V1,V8,etc...
        self.used_symbols = used_symbols
        for i in used_symbols: # set symbols as part of class instead of global variable
            setattr(self,str(i),i)
            setattr(self,"grad{}".format(str(i)),diff(line_equation,i))
        self.l_eq = line_equation
        self.connect = [] # vertex connectivity
        self.ltype = line_type # either "Continuous" or "Discrete"
        self.enclosure_group = enclosure_group # self.lbound_type = lbound_type # "Boundary" or "Interior"
        self.spline = spline_obj
        self.u_start = u_start
        self.u_end = u_end
        self.coords = point_coords
        # self.point_coords = point_coords # generated coords
