# MEEN-672: Surface Class
# 10_23_2026
# Camden L. Hill

from sympy import diff,symbols,simplify
import numpy as np

from Line_Class import Line

class Surface:
    def __init__(self,surface_id,used_symbols,surface_equation): # ,surface_normal_direction):#,surface_id
        self.id = surface_id # S1,S8,etc....
        self.used_symbols = used_symbols
        for i in used_symbols: # set symbols as part of class instead of global variable
            setattr(self,str(i),i)
            setattr(self,"grad{}".format(str(i)),diff(surface_equation,i))
        self.s_eq = surface_equation
        self.s_connect = []
        self.v_cont_names_surface = []
        self.v_disc_names_surface = []
        self.l_edge_names_surface = []
        self.l_cross_names_surface = []
        self.l_cont_names_surface = []
        self.vertices_surface = {}
        self.lines_surface = {}
        # self.s_norm = surface_normal_direction
    
    def remove_duplicate_vertices(self): # Points are determined using three
        if hasattr(self,"n_v") == False:
            self.n_v_surface = len(self.vertices_surface)
        list_remove = [] # indices to be removed
        for i,vertex1 in enumerate(self.v_disc_names_surface[:-1]): # Discrete 
            for j,vertex2 in enumerate(self.v_disc_names_surface[i+1:]):
                val = np.sum(np.abs(self.vertices_surface[vertex1].coord - self.vertices_surface[vertex2].coord)) # abs(self.vertices_surface[i].coord[0] - self.vertices_surface[j].coord[0]) + abs(self.vertices_surface[i].coord[1] - self.vertices_surface[j].coord[1]) + abs(self.vertices_surface[i].coord[2] - self.vertices_surface[j].coord[2])
                # print("({},{}): {}".format(i,j,val))
                if val < 1e-8:
                    list_remove.append(j)
                    val_del = self.vertices_surface.pop(vertex2)
        if len(self.v_cont_names_surface) > 1:
            for i,vertex1 in enumerate(self.v_cont_names_surface[:-1]):
                for j,vertex2 in enumerate(self.v_cont_names_surface[i+1:]):
                    val = np.sum(np.abs(self.vertices_surface[vertex1].coord - self.vertices_surface[vertex2].coord)) # abs(self.vertices_surface[i].coord[0] - self.vertices_surface[j].coord[0]) + abs(self.vertices_surface[i].coord[1] - self.vertices_surface[j].coord[1]) + abs(self.vertices_surface[i].coord[2] - self.vertices_surface[j].coord[2])
                    # print("({},{}): {}".format(i,j,val))
                    if val < 1e-8:
                        list_remove.append(j)
                        val_del = self.vertices_surface.pop(vertex2)
        if len(list_remove) > 0:
            list_remove = list(set(list_remove))
            list_remove.sort(reverse=True)
            for i in list_remove:
                del self.vertices_surface[i]


                    