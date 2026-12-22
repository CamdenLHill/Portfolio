# MEEN-672: Final Project Element Class
# 11_3_2026
# Camden L. Hill

class Element: # assuming linear triangular elements
    def __init__(self,element_id): #,jac_det_lambdified,local_stiffness_mat): #,el_type ,nodes ,connectivity_list
        self.id = element_id
        # self.el_type = el_type # "Linear" or "Quadratic"
        # self.jac_det_lambdified = jac_det_lambdified
        # self.local_stiffness_mat = local_stiffness_mat
        self.node_names = [] # [i.id for i in nodes]
        # self.node_lin_names = self.node_names.copy()
        self.nodes_el = {}
        # self.nodes_el = {}
        # for i,name in enumerate(self.node_names):
        #     self.nodes_el[name] = nodes[i]

    # def jacobian_det(self,x1_val,x2_val,x3_val,y1_val,y2_val,y3_val):
    #     determinant_result = self.jac_det_lambdified(x1_val,x2_val,x3_val,y1_val,y2_val,y3_val)
    #     if determinant_result <= 0:
    #         x1_val,x2_val,x3_val = [x3_val,x2_val,x1_val]
    #         y1_val,y2_val,y3_val = [y3_val,y2_val,y1_val]
    #         self.node_names = [self.node_names[2],self.node_names[1],self.node_names[0]]
    #         determinant_result = self.jac_det_lambdified(x1_val,x2_val,x3_val,y1_val,y2_val,y3_val)
    #     return determinant_result,x1_val,x2_val,x3_val,y1_val,y2_val,y3_val

    # def local_stiffness_mat_calc(self,x1_val,x2_val,x3_val,y1_val,y2_val,y3_val,C11_val,C12_val,C44_val):
    #     determinant_result,x1_val,x2_val,x3_val,y1_val,y2_val,y3_val = self.jacobian_det(x1_val,x2_val,x3_val,y1_val,y2_val,y3_val)
    #     self.local_stiffness = (0.5/determinant_result)*(self.local_stiffness_mat(x1_val,x2_val,x3_val,y1_val,y2_val,y3_val,C11_val,C12_val,C44_val))