# MEEN-672: Final Project Node Class
# 11_3_2026
# Camden L. Hill

class Node:
    def __init__(self,node_id):#,coordinate,u_val=None): # ,node_type,connectivity_list
        self.id = node_id
        # self.node_type = node_type # "Edge", "Interior", "Vertex" #### gmsh eliminate the usefulness of this feature
        self.connect = [] # elemental connectivity
        # self.coord = coordinate
        # if u_val != None:
        #     self.u_val = u_val