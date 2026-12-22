# MEEN-672: Final Project Mesh Class
# 11_3_2026
# Camden L. Hill

import csv

import matplotlib.pyplot as plt
from sympy import lambdify, symbols, Matrix, simplify, zeros
import numpy as np
import gmsh
# from scipy.spatial import ConvexHull
# from scipy.spatial import Delaunay
from scipy.sparse import diags,coo_matrix# ,coo_array
from scipy.sparse.linalg import spsolve,LinearOperator,cg,minres

from hashlib import sha256
import pickle
import dill
import base64
from time import perf_counter

from Node_Class import Node
from Element_Class import Element

class Mesh:
    def __init__(self,surface_class,SCRIPT_DIR):
        self.initial_time = perf_counter()
        self.start_time = self.initial_time
        #### Transferring over relevant data
        self.x,self.y = [surface_class.x,surface_class.y]
        self.v_names = surface_class.v_names_surface
        self.vertices = {i:surface_class.vertices_surface[i] for i in surface_class.v_names_surface}
        self.l_names = surface_class.l_names
        self.l_disc_names_surface = surface_class.l_disc_names_surface
        self.l_cont_names_surface = surface_class.l_cont_names_surface
        self.lines = surface_class.lines
        self.s_coords = surface_class.s_coords
        self.enc_group_names = surface_class.enc_group_names # "0","1",etc
        self.enc_lgroups_dict = surface_class.enc_lgroups_dict # "0":["L1","L2",etc],"etc":[etc]
        self.enc_vgroups_dict = {i:[] for i in self.enc_group_names}
        self.n_directions_density = surface_class.n_directions_density
        self.node_names = []
        # self.node_names_edge = [] # rendered useless as gmsh obliterates existing structures
        # self.node_names_inter = []
        # self.node_names_vert = []
        self.nodes = {}
        self.ele_names = []
        # self.ele_names_lin = [] # rendered useless as gmsh obliterates existing structures
        # self.ele_names_quad = []
        self.elements = {}

        # print(tuple(sorted(vars(self).items())))
        self.working_directory = SCRIPT_DIR
        self.end_time = perf_counter()
        self.print_time()
        print(">    Initialized Mesh Class\n")

    def gmsh_nodal_mesh(self,points_on_line_specification,save_state="yes"):
        self.start_time = perf_counter()
        #### Insert save state
        initial_time,start_time,end_time = (self.initial_time,self.start_time,self.end_time) # copies instead of assigning
        temp_lines,temp_vertices = [self.lines,self.vertices]
        del self.initial_time,self.start_time,self.end_time,self.lines,self.vertices  # have to delete times stamps because randomizes hash
        unique_state_hash = sha256(pickle.dumps(tuple(sorted(vars(self).items())),protocol=5)) # sha256(str(pickle.dumps(self.__dict__)).encode("utf-8"))
        # print(tuple(sorted(vars(self).items())))
        self.lines,self.vertices = [temp_lines,temp_vertices]
        file_path = self.working_directory / "SaveState_4_CreateNodes_{}.csv".format(unique_state_hash.hexdigest())
        if (file_path.is_file() != True) or (save_state != "yes"):
            line_nodes_val = 0
            # node_names_val = 0
            # node_coords = [] # exists for check at end of assembly
            lc = 1 # characteristic length
            gmsh.initialize()
            gmsh.model.add("UnorderedPointsMesh")
            gmsh.option.setNumber("Mesh.ElementOrder", 1)

            # # Linear elements
            # gmsh.option.setNumber("Mesh.ElementOrder", 1)
            gmsh.option.setNumber("Mesh.RecombineAll", 0)

            # # Mesh sizing
            # gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
            # gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
            # gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)

            # gmsh.option.setNumber("Mesh.MeshSizeMin", 0.01)
            # gmsh.option.setNumber("Mesh.MeshSizeMax", 100.0)

            # # Mesh algorithm
            # gmsh.option.setNumber("Mesh.Algorithm", 6)

            gmsh.model.geo.synchronize()

            curveloop_names,curveloop_dict,spline_geo_point = [[],{},{}]
            # created_surfaces,created_geosplines_names,geosplines_dict = [[],[],{},]
            for enc_name in self.enc_group_names: #### This entire loop is to create enclosure groups
                covered_vertices,connect_tuples,start_end_dict = [[],[],{}]
                for i,l_name1 in enumerate(self.enc_lgroups_dict[enc_name][:-1]): # cominatorial to find list of lines in enclosure.
                #     # should never be more than 2 lines at 1 vertex within the same enclosure group
                #     # because solid would be hanging on by a thread so impractical.
                    line1 = self.lines[l_name1]
                    for j,l_name2 in enumerate(self.enc_lgroups_dict[enc_name][i+1:]):
                        j += i + 1
                        line2 = self.lines[l_name2]
                        # shared_vertex = 0
                        for k,vertex1_name in enumerate(line1.connect):
                            vertex1 = self.vertices[vertex1_name]
                            if (vertex1.enclosure_group == enc_name) and (vertex1.id in line2.connect):
                                if vertex1_name not in covered_vertices:
                                    key = (l_name1,l_name2)
                                    attributes = []
                                    if np.array_equal(vertex1.u_dict[l_name1],line1.u_start):
                                        attributes.append("u_start")
                                    elif np.array_equal(vertex1.u_dict[l_name1],line1.u_end):
                                        attributes.append("u_end")
                                    else:
                                        raise ValueError("Line 1: u_start and u_end value don't match vertex u_start/u_end dict")
                                    if np.array_equal(vertex1.u_dict[l_name2],line2.u_start):
                                        attributes.append("u_start")
                                    elif np.array_equal(vertex1.u_dict[l_name2],line2.u_end):
                                        attributes.append("u_end")
                                    else:
                                        raise ValueError("Line 2: u_start and u_end value don't match vertex u_start/u_end dict")
                                    connect_tuples.append(key)
                                    start_end_dict[key] = attributes
                                    covered_vertices.append(vertex1_name)
                                else:
                                    break
                if len(connect_tuples) > 0:
                    sorted_tuples = [connect_tuples[0]]
                    n_tuples = len(connect_tuples)
                    covered_indices = [0]
                    uncovered_indices = list(range(1,n_tuples))
                    for i in range(n_tuples-1): # cominatorial to order tuples
                        tuple1 = sorted_tuples[i]
                        iteratable_indices = []
                        # if tuple1 not in sorted_tuples[1:]:
                        for j in uncovered_indices:
                            if (j not in covered_indices):
                                iteratable_indices.append(j)
                        uncovered_indices = iteratable_indices
                        for j in iteratable_indices:
                            tuple2 = connect_tuples[j]
                            if tuple1 != tuple2:
                                shared_line = 0
                                k = 1 # for k in range(2):
                                for l in range(2): # l = 0 
                                    if tuple1[k] == tuple2[l]:
                                        shared_line = 1
                                        if l == 1:
                                            new_tuple = (tuple2[1],tuple2[0])
                                            connect_tuples[j] = new_tuple
                                            sorted_tuples.append(new_tuple)
                                            val = start_end_dict.pop(tuple2)
                                            start_end_dict[new_tuple] = (val[1],val[0])
                                        else:
                                            sorted_tuples.append(tuple2)
                                        covered_indices.append(j)
                                        break
                                if shared_line == 1:
                                    break
                    
                    self.enc_lgroups_dict[enc_name] = [i[0] for i in sorted_tuples] # replacing enc_group with sorted version
                    for i,l_names in enumerate(sorted_tuples):
                        line1,line2 = [self.lines[l_names[0]],self.lines[l_names[1]]]
                        for j in line1.connect:
                            for k in line2.connect:
                                if j == k:
                                    self.enc_vgroups_dict[enc_name].append(j)
                                    break
                            if j == k:
                                break

                    l_points = []
                    for l_names in sorted_tuples:
                        line1 = self.lines[l_names[0]]# ,self.lines[l_names[1]]]

                        default_spline_vals = [max(self.n_directions_density)]
                        for j in range(len(points_on_line_specification)):
                            if line1.id == points_on_line_specification[j][0]:
                                # val = temp_spline_points.pop(l) # removes value from temporary list for less iterations
                                default_spline_vals.append(points_on_line_specification[j][1])
                                break
                        default_spline_vals = np.max(default_spline_vals)
                        u_vals = np.linspace(line1.u_start,line1.u_end,default_spline_vals) # [:-1] # end points are vertices
                        spline_vals = line1.spline(u_vals).T
                        if start_end_dict[l_names][0] == "u_start":
                            spline_vals = spline_vals[::-1][:-1].T
                        elif start_end_dict[l_names][0] == "u_end":
                            spline_vals = spline_vals[:-1].T
                        else: # if start_end_dict[l_names][0] != "u_end":
                            raise ValueError("u_start or u_end not provided correctly to line.")

                        l_points_temp = [gmsh.model.geo.addPoint(x=spline_vals[0,j],y=spline_vals[1,j],z=0,meshSize=lc) for j in range(default_spline_vals-1)]
                        spline_geo_point[line1.id] = l_points_temp
                        line_nodes_val += (default_spline_vals-1)
                        
                        # if start_end_dict[l_names][0] == "u_start":
                        #     l_points_temp = l_points_temp[::-1]
                        # elif start_end_dict[l_names][0] != "u_end":
                        #     raise ValueError("u_start or u_end not provided correctly to line.")
                        
                        # for j in range(default_spline_vals-1):
                        #     name = "N{}".format(l_points_temp[j])
                        #     self.node_names.append(name)
                        #     self.node_names_edge.append(name)
                        #     node = Node(name,"Edge",spline_vals[:,j],u_val=u_vals[j]) # needs u_val for quad nodes
                        #     self.nodes[name] = node

                        l_points.append(l_points_temp)

                    for i in range(len(sorted_tuples)-1):
                        l_points[i].append(l_points[i+1][0])
                    l_points[i+1].append(l_points[0][0])

                    geospline_list = []
                    for i,l_names in enumerate(sorted_tuples):
                        #### Creating gmsh splines
                        line1 = self.lines[l_names[0]]# ,self.lines[l_names[1]]]
                        # print(line_point_dict[line1.id][:,0],line_point_dict[line1.id][:,-1])
                        geospline_list.append(gmsh.model.geo.addSpline(l_points[i]))
                        # geosplines_dict[line1.id] = gmsh.model.geo.addSpline(l_points[i])
                        # created_geosplines_names.append(line1.id)
                    # geosplines_dict[self.lines[sorted_tuples[-1][0]].id] = gmsh.model.geo.addSpline(l_points[-1][:-1]+[l_points[0][0]])
                    # created_geosplines_names.append(self.lines[sorted_tuples[-1][0]].id)
                    curveloop_dict[enc_name] = gmsh.model.geo.addCurveLoop(geospline_list)
                    curveloop_names.append(enc_name)
                else: #### For continuous lines
                    line1 = self.lines[self.enc_lgroups_dict[enc_name][0]]

                    default_spline_vals = [max(self.n_directions_density)]
                    for j in range(len(points_on_line_specification)):
                        if line1.id == points_on_line_specification[j][0]:
                            # val = temp_spline_points.pop(l) # removes value from temporary list for less iterations
                            default_spline_vals.append(points_on_line_specification[j][1])
                            break
                    default_spline_vals = np.max(default_spline_vals)
                    u_vals = np.linspace(line1.u_start,line1.u_end,default_spline_vals)[:-1] # end points are vertices
                    spline_vals = line1.spline(u_vals)

                    l_points_temp = [gmsh.model.geo.addPoint(x=spline_vals[0,j],y=spline_vals[1,j],z=0,meshSize=lc) for j in range(default_spline_vals-1)]
                    spline_geo_point[line1.id] = l_points_temp
                    line_nodes_val += (default_spline_vals-1)

                    # for j in range(default_spline_vals-1):
                    #     name = "N{}".format(l_points_temp[j])
                    #     self.node_names.append(name)
                    #     self.node_names_edge.append(name)
                    #     node = Node(name,"Edge",spline_vals[:,j],u_val=u_vals[j]) # needs u_val for quad nodes
                    #     self.nodes[name] = node
                    
                    l_points_temp = l_points_temp + [l_points_temp[0]]
                    geo_spline_continuous = gmsh.model.geo.addSpline(l_points_temp)
                    curveloop_dict[enc_name] = gmsh.model.geo.addCurveLoop([geo_spline_continuous])
                    curveloop_names.append(enc_name)
                # surface_tag = gmsh.model.geo.addPlaneSurface([curveloop_dict[enc_name]])
                # created_surfaces.append(surface_tag)

            # for enc_name in self.enc_group_names
            surface_tag = gmsh.model.geo.addPlaneSurface([curveloop_dict[i] for i in curveloop_names]) # [curveloop_dict[curveloop_names[0]]] + [-curveloop_dict[i] for i in curveloop_names[1:]])
            gmsh.model.geo.synchronize()
            s_points_gmsh = [gmsh.model.geo.addPoint(x=self.s_coords[i,0],y=self.s_coords[i,1],z=0,meshSize=lc) for i in range(len(self.s_coords))]
            gmsh.model.geo.synchronize()
            # for i in s_points_gmsh:
            #     name = "N{}".format(node_names_val)
            #     self.node_names.append(name)
            #     self.node_names_inter.append(name)
            #     node = Node(name,"Interior",i) # u_val is None bc interior node and not on line
            #     self.nodes[name] = node
            #     # node_coords.append(i)
            #     # node_names_val += 1
            for enc_name in self.enc_group_names:
                for i,l_name1 in enumerate(self.enc_lgroups_dict[enc_name]):
                    gmsh.model.mesh.embed(0, spline_geo_point[l_name1], 2, surface_tag)
                gmsh.model.mesh.embed(0, s_points_gmsh, 2, surface_tag) # points, point_tags, surface dim, surface tag
            gmsh.model.mesh.generate(2)
            # gmsh.fltk.run()

            # primitive_nodes_gmsh = gmsh.model.mesh.getNodes()
            # primitive_elements_gmsh = gmsh.model.mesh.getElements()
            element_connectivity,element_tag_list,linear_node_tags = [[],[],set([])]
            elementTypes, elementTags, nodeTags = gmsh.model.mesh.getElements(dim=2)
            all_node_tags, all_node_coords, _ = gmsh.model.mesh.getNodes()
            all_node_coords = np.array(all_node_coords).reshape(-1, 3)
            node_coord_dict = {int(tag): coord for tag, coord in zip(all_node_tags, all_node_coords)}
            for elem_type, elem_tags, node_tags in zip(elementTypes, elementTags, nodeTags):
                name, dim, order, num_nodes, local_node_coord, num_prim_nodes = (gmsh.model.mesh.getElementProperties(elem_type))
                if dim != 2 or not name.startswith("Triangle"):
                    continue
                elem_connectivity = np.array(node_tags).reshape(len(elem_tags), num_nodes)
                primary_connectivity = elem_connectivity[:, :num_prim_nodes]
                for elem_tag, primary_nodes in zip(elem_tags, primary_connectivity):
                    element_tag_list.append(int(elem_tag))
                    element_connectivity.append(primary_nodes.astype(int))
                    linear_node_tags.update(primary_nodes)
            self.gmsh_element_connectivity = np.array(element_connectivity, dtype=int)
            self.gmsh_node_coord_dict = {int(i):node_coord_dict[i][:2] for i in linear_node_tags}
            self.gmsh_linear_node_tags = np.array(sorted(linear_node_tags), dtype=int)
            # self.gmsh_coordinate_connectivity = np.array([[self.gmsh_node_coord_dict[int(node)] for node in element]for element in element_connectivity])
            gmsh.clear()
            gmsh.finalize()

            if len(element_connectivity) < line_nodes_val:
                raise ValueError("gmsh failed to even generate a mesh.")
            self.write_state_pickle(file_path,initial_time,start_time,end_time)
        else:
            self.initial_time,self.start_time,self.end_time = (initial_time,start_time,end_time)
            self.read_state_pickle(file_path)
        ######################################################################
        self.end_time = perf_counter()
        self.print_time()
        print(">    Loaded Save: {}".format(not((file_path.is_file() != True) or (save_state != "yes"))))
        print(">    Created gmsh Node & Element Connectivity\n")

    def gmsh_fix_bounds(self,remove_angles,save_state="yes"):
        self.start_time = perf_counter()
        #### Insert save state
        self.remove_angles = remove_angles
        del remove_angles
        ####
        initial_time,start_time,end_time = (self.initial_time,self.start_time,self.end_time) # copies instead of assigning
        temp_lines,temp_vertices = [self.lines,self.vertices]
        del self.initial_time,self.start_time,self.end_time,self.lines,self.vertices  # have to delete times stamps because randomizes hash
        unique_state_hash = sha256(dill.dumps(tuple(sorted(vars(self).items())),protocol=5)) # sha256(str(pickle.dumps(self.__dict__)).encode("utf-8"))
        # print(tuple(sorted(vars(self).items())))
        self.lines,self.vertices = [temp_lines,temp_vertices]
        file_path = self.working_directory / "SaveState_5_Fix_gmsh_garbage_{}.csv".format(unique_state_hash.hexdigest())
        if (file_path.is_file() != True) or (save_state != "yes"):
            line_node_dict = {}
            # node_tag_list = [i for i in self.gmsh_linear_node_tags]
            gmsh_coords = np.array([self.gmsh_node_coord_dict[i] for i in self.gmsh_linear_node_tags])
            # node_tag_list = np.array(node_tag_list)
            temp_gmsh_coords,temp_node_tag_list = [gmsh_coords.copy(),self.gmsh_linear_node_tags.copy()] # node_tag_list.copy()]
            for enc_name in self.enc_group_names: #### This entire loop is to create enclosure groups
                for i,l_name1 in enumerate(self.enc_lgroups_dict[enc_name]):
                #### Rough cut of points on line edge
                    # line_node_dict[l_name1] = []
                    line1 = self.lines[l_name1]
                    line1_eq = lambdify((line1.x,line1.y),line1.l_eq,modules="numpy")
                    evaled_points = np.abs(line1_eq(temp_gmsh_coords[:,0],temp_gmsh_coords[:,1]))
                    precision = np.linspace(-10,1,36)
                    for j in range(len(precision)):
                        line1_points_abs = evaled_points < (10**(precision[j])) # np.where(
                        num_points_included = np.count_nonzero(line1_points_abs)
                        # print(num_points_included)
                        if num_points_included > 16: # arbitrary
                            break
                    line1_points_abs = evaled_points < (10**(precision[j+5]))
                    line_node_dict[l_name1] = temp_node_tag_list[line1_points_abs]
                    temp_gmsh_coords = temp_gmsh_coords[~line1_points_abs]
                    temp_node_tag_list = temp_node_tag_list[~line1_points_abs]
            del gmsh_coords,temp_gmsh_coords,temp_node_tag_list,evaled_points,line1_points_abs,line1_eq,line1

            # default_remove_angle = np.cos(12*(np.pi/180))
            list_remove = []
            for enc_name in self.enc_group_names:
                for i,l_name1 in enumerate(self.enc_lgroups_dict[enc_name]):
                    for j in self.remove_angles:
                        if l_name1 == j[0]:
                            remove_angle = j[1]
                        # else:
                        #     remove_angle = np.cos(0.01*(np.pi/180))
                            examined_nodes = line_node_dict[l_name1]
                            temp_elements,temp_elements_node,temp_elements_point_ind = [[],[],[]]
                            for k,connectivity in enumerate(self.gmsh_element_connectivity):
                                shared_connect_val = []
                                for l,node in enumerate(connectivity):
                                    if node in examined_nodes:
                                        shared_connect_val.append(l)
                                if len(shared_connect_val) >= 2:
                                    temp_elements.append(connectivity)
                                    temp_elements_node.append(k)
                                    temp_elements_point_ind.append(shared_connect_val)
                            # fig, ax = plt.subplots()
                            # for i,connectivity in enumerate(temp_elements):
                            #     coords = np.array([self.gmsh_node_coord_dict[connectivity[j]] for j in range(len(connectivity))])
                            #     ax.plot(coords[:,0],coords[:,1],color="orange",linewidth=4)

                            for p,connectivity in enumerate(temp_elements): # if points are both on line (rough cut)
                                n_connect = len(connectivity)
                                coords = [self.gmsh_node_coord_dict[connectivity[m]] for m in range(n_connect)]
                                vectors = np.array([coords[-1]] + coords[:-1]) - np.array(coords)
                                vector_norm = np.linalg.norm(vectors,axis=1)
                                angles = [np.dot(vectors[m-1],-vectors[m])/(vector_norm[m-1]*vector_norm[m]) for m in range(n_connect)]
                                for m in range(n_connect): # temp_elements_point_ind[i]:
                                    if (angles[m] > 0):
                                        if (np.abs(angles[m]) > remove_angle):
                                            # coords = np.array(coords)
                                            # ax.plot(coords[:,0],coords[:,1],color="blue",linewidth=2)
                                            list_remove.append(temp_elements_node[p])
                                            break
                            # ax.set_xlabel('X Axis')
                            # ax.set_ylabel('Y Axis')
                            # plt.grid()
                            # plt.show()
            list_remove = list(set(list_remove))
            self.removed_elements = self.gmsh_element_connectivity[list_remove]
            self.gmsh_element_connectivity = np.delete(self.gmsh_element_connectivity,list_remove,axis=0)
            self.line_node_dict = line_node_dict # contains nodes close to or on line

            x1,x2,x3,y1,y2,y3 = symbols("x1 x2 x3 y1 y2 y3")
            C11,C12,C44 = symbols("C11 C12 C44")
            C = Matrix([[C11,C12,0],[C12,C11,0],[0,0,C44]])
            J = Matrix([[x2-x1,y2-y1],[x3-x1,y3-y1]])
            self.Jdet = lambdify((x1,x2,x3,y1,y2,y3),J.det(),modules="numpy")
            # Jinv = J.inv()
            B = Matrix([[y2-y3,0,y3-y1,0,y1-y2,0],
                        [0,x3-x2,0,x1-x3,0,x2-x1],
                        [x3-x2,y2-y3,x1-x3,
                         y3-y1,x2-x1,y1-y2]])
            BTCB = B.T*C*B
            # BTCB[2:4,0:2] = Matrix([[0,0],[0,0]])
            # BTCB[4:6,0:4] = Matrix([[0,0,0,0],[0,0,0,0]]) # Makes BTCB Upper Triangular
            # BTCB = Matrix([BTCB[0:2,0:2],BTCB[0:2,2:4],BTCB[0:2,4:6],BTCB[2:4,2:4],BTCB[2:4,4:6],BTCB[4:6,4:6]])
            BTCB = BTCB[0,0:6].row_join(BTCB[1,1:6]).row_join(BTCB[2,2:6]).row_join(BTCB[3,3:6]).row_join(BTCB[4,4:6]).row_join(BTCB[5,5:6])
            self.BTCB = lambdify((x1,x2,x3,y1,y2,y3,C11,C12,C44),BTCB,modules="numpy") # BTCB(0,1,0,1,0,1,1e5,1e5,1e5)

            #### Need to label elements and make nodal connectivity correspond to element names
            # self.el_name_to_ind = {}
            for i,connectivity in enumerate(self.gmsh_element_connectivity):
                connectivity = list(connectivity)
                el_name = "E{}".format(i+1)
                self.ele_names.append(el_name)
                self.elements[el_name] = Element(el_name) # ,Jdet,BTCB)
                # self.el_name_to_ind[el_name] = i
                self.elements[el_name].node_names = connectivity
                for j,connect in enumerate(connectivity):
                    node_name = "N{}".format(connect)
                    # connectivity_minus1 = connectivity[:j] + connectivity[j+1:]
                    if node_name not in self.node_names: #### Creates node dictionary
                        node = Node(node_name)#,self.gmsh_node_coord_dict[connect])
                        # node.connect = connectivity_minus1
                        self.nodes[node_name] = node
                        self.node_names.append(node_name)
                    # for k in connectivity_minus1:
                    #     if k not in self.nodes[node_name].connect:
                    #         self.nodes[node_name].connect.append(k)
                    self.elements[el_name].nodes_el[node_name] = self.nodes[node_name]
                self.nodes[node_name].connect.append(i+1)

            #### Deleting all useless memory consuming data before beginning stiffness matrix and forcing vector formation
            del self.v_names,self.vertices,self.l_disc_names_surface,self.l_cont_names_surface,self.s_coords,self.enc_lgroups_dict,self.enc_vgroups_dict
            # del self.lines,self.enc_group_names,self.l_names
            self.write_state_dill(file_path,initial_time,start_time,end_time)
        else:
            self.initial_time,self.start_time,self.end_time = (initial_time,start_time,end_time)
            self.read_state_dill(file_path)
        ######################################################################
        self.end_time = perf_counter()
        self.print_time()
        print(">    Loaded Save: {}".format(not((file_path.is_file() != True) or (save_state != "yes"))))
        print(">    Created Nodes Objects & Global Mesh\n")

    def stiffness_force_assembly(self,thickness,elastic_modulus,poisson,EBCs,NBCs,save_state="yes"):
        self.start_time = perf_counter()
        #### Insert save state
        self.thickness,self.elastic_modulus,self.poisson,self.EBCs,self.NBCs = [thickness,elastic_modulus,poisson,EBCs,NBCs]
        initial_time,start_time,end_time,BTCB,Jdet = (self.initial_time,self.start_time,self.end_time,self.BTCB,self.Jdet) # copies instead of assigning
        del thickness,elastic_modulus,poisson,EBCs,NBCs,self.initial_time,self.start_time,self.end_time,self.BTCB,self.Jdet  # have to delete times stamps because randomizes hash
        unique_state_hash = sha256(pickle.dumps(tuple(sorted(vars(self).items())),protocol=5)) # sha256(str(pickle.dumps(self.__dict__)).encode("utf-8"))
        # print(tuple(sorted(vars(self).items())))
        self.initial_time,self.start_time,self.end_time,self.BTCB,self.Jdet = [initial_time,start_time,end_time,BTCB,Jdet]
        del initial_time,start_time,end_time,BTCB
        file_path = self.working_directory / "SaveState_6_Create_Stiffness_{}.csv".format(unique_state_hash.hexdigest())
        if (file_path.is_file() != True) or (save_state != "yes"):
            C11_val,C12_val,C44_val = [(self.elastic_modulus*(1-self.poisson))/((1+self.poisson)*(1-(2*self.poisson))),
                                       (self.elastic_modulus*self.poisson)/((1+self.poisson)*(1-(2*self.poisson))),
                                        self.elastic_modulus/(2*(1+self.poisson))]
            # del self.gmsh_node_coord_dicts
            list_remove = []
            for i,el_name in enumerate(self.ele_names):
                element = self.elements[el_name]
                coords = [self.gmsh_node_coord_dict[node_name] for node_name in element.node_names] # ["N{}".format(node_name)]
                element.J_val = self.Jdet(coords[0][0],coords[1][0],coords[2][0],
                                          coords[0][1],coords[1][1],coords[2][1])
                if element.J_val <= 0:
                    if element.J_val == 0:
                        list_remove.append(i)
                        # break
                    else: # change the element orientation
                        element.nodes_names = [element.node_names[0],element.node_names[2],element.node_names[1]]
                        coords = [self.gmsh_node_coord_dict[node_name] for node_name in element.node_names]
                        element.J_val = self.Jdet(coords[0][0],coords[1][0],coords[2][0],
                                                coords[0][1],coords[1][1],coords[2][1])
            self.ele_names = [val for i, val in enumerate(self.ele_names) if i not in list_remove]
            del list_remove,element,i,el_name,coords

            self.node_to_ind = {int(name[1:]): i for i, name in enumerate(self.node_names)}
            # node_to_dof = {name: np.array([2*i, 2*i+1]) for name, i in self.node_to_ind.items()}
            local_rows, local_cols = np.triu_indices(6)
            n_local_rows = len(local_rows)
            n_elements = len(self.ele_names) # len(self.elements)
            n_entries = n_local_rows * n_elements
            rows_cols = np.empty(shape=(n_entries,2), dtype=np.uint32)
            # cols = np.empty(n_entries, dtype=np.int32)
            vals = np.empty(n_entries, dtype=np.float64)

            entry = 0
            for element in [self.elements[el_name] for el_name in self.ele_names]:
                node_indices = np.array([self.node_to_ind[name] for name in element.node_names])
                global_dofs = ((2*node_indices[:, None]) + np.array([0, 1])).flatten()
                coords = [self.gmsh_node_coord_dict[node] for node in element.node_names]
                K_local = (1 / element.J_val) * self.BTCB(coords[0][0], coords[1][0], coords[2][0],
                                                        coords[0][1], coords[1][1], coords[2][1],
                                                        C11_val, C12_val, C44_val)
                global_rows = global_dofs[local_rows]
                global_cols = global_dofs[local_cols]
                rows_cols[entry:entry+n_local_rows,0] = np.minimum(global_rows,global_cols) # global_dofs[local_rows]
                rows_cols[entry:entry+n_local_rows,1] = np.maximum(global_rows,global_cols) # global_dofs[local_cols]
                vals[entry:entry+n_local_rows] = K_local # [local_rows, local_cols]
                entry += n_local_rows
            del K_local,coords,global_dofs,node_indices,entry,n_local_rows,local_rows,local_cols,global_rows,global_cols #element.J_val

            # for element in [self.elements[el_name] for el_name in self.ele_names]:
            #     node_indices = np.array([self.node_to_ind[name] for name in element.node_names])
                # line_node_dict
            #### Apparently useless as coo already adds identical index values together and gets rid of zeroes
            #### Decide to do this anyways to simplify force EBC implementation
            unique_rows_cols, inverse_idx = np.unique(rows_cols,axis=0,return_inverse=True) # condenses similar indices together
            del rows_cols
            unique_vals = np.bincount(inverse_idx,weights=vals,minlength=len(unique_rows_cols))
            # unique_vals = np.zeros(len(unique_rows_cols), dtype=np.float64)
            # np.add.at(unique_vals, (slice(None), inverse_idx), vals)
            del vals,inverse_idx
            zero_mask = unique_vals != 0 # np.nonzero(
            vals = unique_vals[zero_mask]
            del unique_vals
            # unique_rows_cols = unique_rows_cols[zero_mask,:]
            rows = unique_rows_cols[zero_mask,0]
            cols = unique_rows_cols[zero_mask,1]
            del zero_mask,unique_rows_cols
            #### Already sorted
            # row_sort_array = np.argsort(rows)
            # rows = rows[row_sort_array]
            # cols = cols[row_sort_array]
            # vals = vals[row_sort_array]
            # del row_sort_array

            for i,row_ind in enumerate(rows):
                if cols[i] < row_ind:
                    raise IndexError("Lower Triangular Matrix being produced instead of upper.")

            # K_upper = coo_matrix((vals, (rows, cols)),shape=(n_mat, n_mat)).tocsr() # coo_array((sym_vals, (sym_rows, sym_cols)), shape=(n_mat, K_upper)).tocsr()
            # del rows,cols, vals
            # K_global = K_upper + K_upper.T - diags(K_upper.diagonal())

            n_mat = 2*len(self.node_names)
            F_vect = np.zeros(n_mat)
            # fixed_dofs = {}
            # for line in self.EBCs:
            #     line_nodes = self.line_node_dict[line[0]]
            #     for node in line_nodes:
            #         if node in self.node_to_ind:
            #             node_ind = self.node_to_ind[node]
            #             fixed_dofs[2*node_ind] = line[1][0]
            #             fixed_dofs[2*node_ind+1] = line[1][1]
            # fixed_indices = np.array(list(fixed_dofs.keys()))
            # fixed_values = np.array(list(fixed_dofs.values()))
            # F_vect -= K_global[:,fixed_indices] @ fixed_values
            # del fixed_indices,fixed_values
            # K_global = K_global.tolil()

            # for dof,value in fixed_dofs.items():
            #     K_global[:,dof] = 0
            #     K_global[dof,:] = 0
            #     K_global[dof,dof] = 1
            #     F_vect[dof] = value

            # K_global = K_global.tocsr()
            nodes_used = list(self.node_to_ind.keys())
            for line in self.EBCs:
                # n_entries_new = len(rows)
                list_remove = []
                line_nodes = self.line_node_dict[line[0]]
                for j in line_nodes:
                    if j in nodes_used:
                        node_ind = self.node_to_ind[j]
                        row_inds = [(2*node_ind), (2*node_ind)+1] # u & v ind
                        node_urow_ind_start,node_vrow_ind_start = [np.searchsorted(rows,row_inds[0],side="left"),
                                                                np.searchsorted(rows,row_inds[1],side="left")]
                        node_urow_ind_end,node_vrow_ind_end = [np.searchsorted(rows,row_inds[0],side="right"), # rows[node_urow_ind_start:]
                                                            np.searchsorted(rows,row_inds[1],side="right")]# rows[node_urow_ind_start:]
                        # if row_inds[1] == (n_mat-1):
                        #     node_urow_ind_end,node_vrow_ind_end = [n_entries_new,n_entries_new]
                        #     node_vrow_ind_start,node_vrow_ind_end = [np.searchsorted(rows,row_inds[1]),n_entries_new]
                        # else:
                        #     node_urow_ind_start,node_urow_ind_end = [np.searchsorted(rows,row_inds[0]),np.searchsorted(rows,row_inds[0]+1)]
                        #     node_vrow_ind_start,node_vrow_ind_end = [np.searchsorted(rows,row_inds[1]),np.searchsorted(rows,row_inds[1]+1)]
                        for k,inds in enumerate([[int(node_urow_ind_start),int(node_urow_ind_end)],[int(node_vrow_ind_start),int(node_vrow_ind_end)]]):
                            vals[inds[0]] = 1
                            F_vect[cols[inds[0]]] = line[1][k]
                            # list_remove.append(inds[0])
                            for l in range(inds[0]+1,inds[1]):
                                # if rows[l] == row_inds[k]:
                                #     if cols[l] == row_inds[k]:
                                #         vals[l] = 1
                                #     else:
                                F_vect[cols[l]] -= (vals[l]*line[1][k])
                                list_remove.append(l)
                rows = np.delete(rows,list_remove,axis=0)
                cols = np.delete(cols,list_remove,axis=0)
                vals = np.delete(vals,list_remove,axis=0)

            K_upper = coo_matrix((vals, (rows, cols)),shape=(n_mat, n_mat)).tocsr() # coo_array((sym_vals, (sym_rows, sym_cols)), shape=(n_mat, K_upper)).tocsr()
            del rows,cols, vals
            diag = K_upper.diagonal()
            def sym_matvec(v):
                return K_upper @ v + K_upper.T @ v - diag * v
            K_global = LinearOperator(shape=(n_mat,n_mat), matvec=sym_matvec, dtype=np.float64)

            # n_elements = len()
            for line in self.NBCs:
                line_name = line[0]
                traction_vect = line[1] # np.array(line[1])
                line_nodes = self.line_node_dict[line_name]
                point_dict = {j:[] for j in line_nodes}
                for j in line_nodes:
                    for l,connect in enumerate(self.gmsh_element_connectivity):
                        if j in connect:
                            point_dict[j].append(l)
                for j in line_nodes:
                    if len(point_dict[j]) == 0:
                        point_dict.pop(j)
                    else:
                        point_dict[j] = np.array(point_dict[j])
                line_nodes = list(point_dict.keys())
                for j in range(len(line_nodes) - 1):
                    for k in range(j+1,len(line_nodes)): # combinatorial
                        node_1,node_2 = [line_nodes[j],line_nodes[k]]
                        combined_arrays = np.append(point_dict[node_1],point_dict[node_2])
                        if len(combined_arrays) != len(np.unique(combined_arrays)): # np.isin(point_dict[node_1],point_dict[node_2]).any()
                            ind_1,ind_2 = [self.node_to_ind[node_1],self.node_to_ind[node_2]]
                            #     mesh.stiffness_force_assembly(thickness,elastic_modulus,poisson,EBCs,NBCs,save_state="yes")
                            #   KeyError: np.int64(1921)
                            x1, y1 = self.gmsh_node_coord_dict[node_1]
                            x2, y2 = self.gmsh_node_coord_dict[node_2]
                            vect = [x2-x1,y2-y1]
                            el_edge_length = np.sqrt(((vect[0])**2) + ((vect[1])**2))
                            # cos_theta = vect[0]/el_edge_length # unit vector of [1,0]
                            # if cos_theta >= 0:
                            np.add.at(F_vect,
                            np.array([(2*ind_1),(2*ind_1)+1,(2*ind_2),(2*ind_2)+1]),
                            (el_edge_length*0.5) * np.array([traction_vect[0],traction_vect[1],traction_vect[0],traction_vect[1]]))
            del line_name,traction,line_nodes, point_dict,node_1,node_2,combined_arrays,ind_1,ind_2,x1,x2,y1,y2,edge_length

            ####### Multiply entire stiffness matrix by 2 from t/2
            F_vect *= 2
            self.end_time = perf_counter()
            self.print_time()
            print(">    Assembled Stiffness Matrix & Forcing Vector. Starting Solution Step")
            self.start_time = perf_counter()
            displacements, exit_code = minres(K_global, F_vect, rtol=1e-20) # cg(K_global, F_vect, atol=1e-5)
            self.end_time = perf_counter()
            self.print_time()
            print(">    Found Displacement Solution")
            self.start_time = perf_counter()
            self.x_displacements = displacements[::2]
            self.y_displacements = displacements[1::2]
            self.total_displacements = np.sqrt(np.power(self.x_displacements,2)+np.power(self.y_displacements,2))

            del self.BTCB

            self.write_state_pickle(file_path,initial_time,start_time,end_time)
        else:
            self.initial_time,self.start_time,self.end_time = (initial_time,start_time,end_time)
            self.read_state_pickle(file_path)
        ######################################################################
        self.end_time = perf_counter()
        self.print_time()
        print(">    Loaded Save: {}".format(not((file_path.is_file() != True) or (save_state != "yes"))))
        print(">    Created Sparse Stiffness Matrix, Created Forcing Vector, & Solved Matrix\n")

    def write_state_pickle(self,file_path,initial_time,start_time,end_time):
        with open(str(file_path), mode='w', encoding='utf-8') as file:
            plane_binary = pickle.dumps(tuple(sorted(vars(self).items()))) # pickle.dumps(tuple(sorted(vars(self).items()))) # pickle.dumps(self.__dict__)
            file.write(str(base64.b64encode(plane_binary).decode('utf-8')))
        self.initial_time,self.start_time,self.end_time = [initial_time,start_time,end_time]

    def read_state_pickle(self,file_path):
        with open(str(file_path), mode='r', encoding='utf-8') as file:
            reader = csv.reader(file)
            for row in reader:
                class_variable_dictionary = dict(pickle.loads(base64.b64decode(row[0].encode('utf-8')))) # dict(pickle.loads(base64.b64decode(row[0].encode('utf-8')))) # loads in dictionary
                # del class_variable_dictionary["end_time"],class_variable_dictionary["start_time"],class_variable_dictionary["initial_time"]
                for key, value in class_variable_dictionary.items(): # assigns iterms
                    setattr(self, key, value)

    def write_state_dill(self,file_path,initial_time,start_time,end_time):
        with open(str(file_path), mode='w', encoding='utf-8') as file:
            plane_binary = dill.dumps(tuple(sorted(vars(self).items()))) # pickle.dumps(tuple(sorted(vars(self).items()))) # pickle.dumps(self.__dict__)
            file.write(str(base64.b64encode(plane_binary).decode('utf-8')))
        self.initial_time,self.start_time,self.end_time = [initial_time,start_time,end_time]

    def read_state_dill(self,file_path):
        with open(str(file_path), mode='r', encoding='utf-8') as file:
            reader = csv.reader(file)
            for row in reader:
                class_variable_dictionary = dict(dill.loads(base64.b64decode(row[0].encode('utf-8')))) # dict(pickle.loads(base64.b64decode(row[0].encode('utf-8')))) # loads in dictionary
                # del class_variable_dictionary["end_time"],class_variable_dictionary["start_time"],class_variable_dictionary["initial_time"]
                for key, value in class_variable_dictionary.items(): # assigns iterms
                    setattr(self, key, value)

    def print_time(self):
        print("Process Time: {:.4f} sec, Total Time: {:.4f} sec".format(self.end_time-self.start_time,self.end_time-self.initial_time))



#####################################  DEPRECATED  #########################################################################


    # def order_coordinates(self,points,n_ind1_add=2,l_name=None): # points = np.array
    #     def cone_iterations(p_num,previous_vector,sorted_vectors,order_points,full_sort="yes"): # p_num = num points looking into the future
    #         if full_sort == "yes":
    #             #### Sort according to Euclidean Distance
    #             d_vects = sorted_vectors - order_points[-1] # unsorted
    #             distances = np.linalg.norm(d_vects, axis=1)
    #             sorted_indices = np.argsort(distances)
    #             sorted_vectors = sorted_vectors[sorted_indices]
    #             sorted_indices = sorted_indices[:p_num]
    #         else: #full_sort == "no":
    #             d_vects = sorted_vectors[:p_num] - order_points[-1] # unsorted
    #             distances = np.linalg.norm(d_vects, axis=1)
    #             sorted_indices = np.argsort(distances)
    #             sorted_vectors[:p_num] = sorted_vectors[:p_num][sorted_indices]

    #         #### If theta lies within quadrant 1 & 4
    #         d_vects = d_vects[sorted_indices] # sorted
    #         distances = distances[sorted_indices] # sorted
    #         dot_vects = np.dot(d_vects,previous_vector) # sorted #[sorted_indices]
    #         check_sign = ~np.signbit(dot_vects) # sorted
    #         new_sorted_indices = sorted_indices[check_sign] # sorted # True if in quadrant 1 or 4
    #         n_sorted_indices = len(new_sorted_indices)
    #         if n_sorted_indices == 1: # Weak Condition: -90 degrees to +90 degrees (more likely to occur than 0)
    #             ind_remove = np.argmax(sorted_indices == new_sorted_indices[0])
    #             full_sort = "yes"
    #         elif n_sorted_indices == 0: # NO Weak Condition Fulfilled
    #             ind_remove = 0
    #             full_sort = "no"
    #         else: # Focused Condition: -cone_angle to +cone_angle
    #             # d_vects = d_vects[check_sign]
    #             distances = distances[check_sign]
    #             previous_vector_mag = np.linalg.norm(previous_vector)
    #             unit_vector_dot = dot_vects[check_sign] / (previous_vector_mag*distances) # sorted
    #             angle_sorted_indices = new_sorted_indices[np.logical_and.reduce([~np.signbit(unit_vector_dot),unit_vector_dot > cone_angle])]
    #             # angle_sorted_indices = angle_sorted_indices[sorted_vectors[angle_sorted_indices] > cone_angle]
    #             if len(angle_sorted_indices) == 0:
    #                 ind_remove = np.argmax(sorted_indices == new_sorted_indices[0])
    #                 full_sort = "yes"
    #             else:
    #                 ind_remove = np.argmax(sorted_indices == angle_sorted_indices[0])
    #                 full_sort = "yes"
    #         # if l_name == "L5":
    #         #     temp_array = np.array(order_points)
    #         #     fig, ax = plt.subplots()
    #         #     ax.plot(temp_array[:,0],temp_array[:,1],color="red",linewidth=2)
    #         #     scat = ax.scatter(temp_array[:,0],temp_array[:,1], c="purple",s=20)
    #         #     scat = ax.scatter(sorted_vectors[:p_num][:,0],sorted_vectors[:p_num][:,1], c="green",s=20)
    #         #     # scat = ax.scatter(sorted_vectors[new_sorted_indices][:,0],sorted_vectors[new_sorted_indices][:,1], c="orange",s=30)
    #         #     plt.grid()
    #         #     plt.show()
    #         #     print()
    #         order_points.append(sorted_vectors[ind_remove])
    #         sorted_vectors = np.delete(sorted_vectors,[ind_remove],axis=0)
    #         return sorted_vectors,order_points,full_sort

    #     ind_remove = []
    #     for i in range(points.shape[0]-1): #### combinatorial loop to REMOVE points 
    #         for j in range(i+1,points.shape[0]):
    #             val = np.linalg.norm(points[i,:] - points[j,:])
    #             if (val < 1e-12) or np.isnan(val):
    #                 ind_remove.append(j)
    #                 break
    #     ind_remove = list(set(ind_remove))
    #     points = np.delete(points,ind_remove,axis=0)
    #     # print(ind_remove)
    #     order_points = [points[0]]
    #     sorted_vectors = np.delete(points,[0],axis=0) # points[sorted_indices,columns].T # np.take_along_axis(points, sorted_indices[:, np.newaxis], axis=0) # points[sorted_indices,:]
    #     #### 1 Iteration
    #     distances = np.linalg.norm(sorted_vectors - order_points[-1], axis=1)
    #     sorted_indices = np.argsort(distances)
    #     sorted_vectors = sorted_vectors[sorted_indices]
    #     order_points.append(sorted_vectors[0])
    #     sorted_vectors = np.delete(sorted_vectors,[0],axis=0)

    #     ind1 = 1 + n_ind1_add #### constant# ind1 > ind2 number of next closest points compared
    #     cone_angle = 0.5 # (1/(2**0.5))
    #     n_iter = len(points)-2 # -2 for initial points #### (Wrong:) -1 for algorithm
    #     n_ind2_added = 8
    #     n_ind2_potential = round(0.4*n_iter)
    #     if n_ind2_potential > n_ind2_added:
    #         n_ind2_added = n_ind2_potential
    #     full_sort = "yes" # 3 # how many iterations it takes for the algorithm to sort all the points again
    #     #### backfill
    #     remaining_inds = n_iter - ind1 # first phase descending, constant, second phase descending to ind1 = 1
    #     # if n_iter <= 0: # 2 #### Should never really occur
    #     #     iter_list = [0,0,0]
    #     #     # order_points.append(sorted_vectors[-1])
    #     if (remaining_inds - n_ind2_added) <= 0:
    #         iter_list = [0,0,n_iter-1] # last iteration must have at least one point with algorithm
    #         ind1 = n_iter-1
    #     else: # if (remaining_inds - n_ind2_added) > 0:
    #         iter_list = [n_ind2_added-1,n_iter - ind1 - n_ind2_added,ind1]
    #         ind1 += n_ind2_added-1
    #         ind2 = ind1
    #     if len(points) != (sum(iter_list)+2+1): #len(order_points):
    #         raise ValueError("Unequal number of points. Iteration partititioning is incorrect.")

        # previous_vector = order_points[-1]-order_points[-2] # order_points[-1]-order_points[-2] # a_vect
        # sorted_vectors,order_points,full_sort = cone_iterations(ind1+1,previous_vector,sorted_vectors,order_points,full_sort)
        # for i in range(iter_list[0]):
        #     previous_vector = order_points[-1]-(0.5*(order_points[-2] + order_points[-3])) # order_points[-1]-order_points[-2] # a_vect
        #     sorted_vectors,order_points,full_sort = cone_iterations(ind2,previous_vector,sorted_vectors,order_points,full_sort)
        #     ind1 -= 1
        # for i in range(iter_list[1]):
        #     previous_vector = order_points[-1]-(0.5*(order_points[-2] + order_points[-3])) # order_points[-1]-order_points[-2] # a_vect
        #     sorted_vectors,order_points,full_sort = cone_iterations(ind1,previous_vector,sorted_vectors,order_points,full_sort)
        #     # temp_array = np.array(order_points)
        #     # fig, ax = plt.subplots()
        #     # ax.plot(temp_array[:,0],temp_array[:,1],color="red",linewidth=2)
        #     # scat = ax.scatter(temp_array[:,0],temp_array[:,1], c="purple",s=20)
        #     # scat = ax.scatter(sorted_vectors[:ind1][:,0],sorted_vectors[:ind1][:,1], c="green",s=20)
        #     # # scat = ax.scatter(sorted_vectors[:p_num][sorted_indices][:,0],sorted_vectors[:p_num][sorted_indices][:,1], c="orange",s=30)
        #     # plt.grid()
        #     # plt.show()
        #     # print()
        # for i in range(iter_list[2]):
        #     previous_vector = order_points[-1]-(0.5*(order_points[-2] + order_points[-3])) # order_points[-1]-order_points[-2] # a_vect
        #     sorted_vectors,order_points,full_sort = cone_iterations(ind1,previous_vector,sorted_vectors,order_points,full_sort)
        #     ind1 -= 1
    
        # return np.array(order_points)

            # slicing_ind_list = ((0,1,2),(1,3,4),(2,4,5))
            # rows,cols,vals = [np.array([]),np.array([]),np.array([])]
            # remaining_node_dict,remaining_node_keys,completed_node_keys = [{},[],[]]
            # for i,node_name in enumerate(self.node_names):
            #     node = self.nodes[node_name]
            #     # K_condensed = np.zeros(shape=(2,len(node.connect)),dtype="float64")
            #     global_indices = [self.el_name_to_ind[j] for j in node.connect]
            #     row_dict,row_names = [{},[]] # diagonal row elements
            #     for j,el_name in enumerate(node.connect):
            #         element = self.elements[el_name]
            #         local_node_names = [element.nodes_names[k] for k in range(3)]
            #         if el_name not in remaining_node_keys:
            #             el_node_coords = [self.gmsh_node_coord_dict[k] for k in local_node_names]
            #             K_local = (1/element.J_val)*self.BTCB(el_node_coords[0][0],el_node_coords[1][0],el_node_coords[2][0],
            #                                                   el_node_coords[0][1],el_node_coords[1][1],el_node_coords[2][1],
            #                                                   C11_val,C12_val,C44_val)
            #             remaining_node_dict[el_name] = K_local # [np.array([K_local[0],K_local[3],K_local[5]]),
            #                                             # np.array([K_local[1],K_local[2],K_local[4]])] #{local_node_names[0]:(K_local[0],K_local[1],K_local[2]),
            #                                             #local_node_names[1]:(K_local[1],K_local[3],K_local[4]),
            #                                             # local_node_names[2]:(K_local[2],K_local[4],K_local[5])}
            #             remaining_node_keys.append(el_name)
            #             del element.J_val

            #         # np.nonzero
            #         for k,K_local in remaining_node_dict[el_name][slicing_ind_list[j]]:
            #             u_name = local_node_names[k]
            #             if u_name not in row_names:
            #                 row_dict[u_name] = remaining_node_dict[el_name][node_name].pop(u_name) # np.zeros(shape=(2,2),dtype="float64")
            #                 row_names.append(u_name)
            #             row_dict
            #             row_names.append()

            #         for k in remaining_node_dict[el_name][element.node_names[j]]# [element.node_names[:j]] + [element.node_names[j+1:]]:
            #             if k not in row_names:
            #                 row_dict[k] = remaining_node_dict[el_name][node_name].pop(k) # np.zeros(shape=(2,2),dtype="float64")
            #                 row_names.append(k)
            #             else:
            #                 row_dict[k] += remaining_node_dict[el_name][node_name].pop(k)
            #             if len(remaining_node_dict[el_name][node_name].keys()) == 0:
            #                 remaining_node_dict[el_name][node_name].pop(node_name)
            #         if len(remaining_node_dict[el_name].keys()) == 0: # Element is completely used up
            #             remaining_node_dict.pop(el_name)
            #             completed_node_keys.append(el_name)

            #     for j,ind in enumerate(row_names):
            #         temp_rows,temp_cols,temp_vals = [i+np.array([0,0,1,1]),
            #                                         np.argmax(self.node_names==ind) + np.array([0,1,0,1]),
            #                                         row_dict[k].flatten()]
            #         rows = np.concatenate([rows,temp_rows])
            #         cols = np.concatenate([cols,temp_cols])
            #         vals = np.concatenate([vals,temp_vals])

            # elementTypes, elementTags, nodeTags = gmsh.model.mesh.getElements(dim=2, tag=-1)
            # for elem_type, elem_tags, node_tags in zip(elementTypes, elementTags, nodeTags):
            #     name, dim, order, num_nodes, local_node_coord, num_prim_nodes = (gmsh.model.mesh.getElementProperties(elem_type))
            #     if order == 1:
            #         # All nodes in a 1st order element are linear nodes
            #         linear_node_tags.update(node_tags)
            #     elif order > 1:
            #         # For higher-order elements, only the first 'num_prim_nodes' are the linear vertex nodes
            #         nodes_per_elem = len(node_tags) // len(elem_tags)
            #         for i in range(len(elem_tags)):
            #             elem_nodes = node_tags[i * nodes_per_elem : i * nodes_per_elem + nodes_per_elem]
            #             linear_node_tags.update(elem_nodes[:num_prim_nodes])

            #     # Now convert back to a sorted list of unique linear node tags
            #     linear_node_tags = sorted(list(linear_node_tags))
            #     # if elem_type == 2:  # 2 corresponds to 3-node triangles
            #     # Reshape flat array into a matrix where each row contains the element's node IDs
            #     connectivity = np.array(linear_node_tags).reshape(-1, 3)
            # elem_tags, node_tags = gmsh.model.mesh.getElementsByType(2, tag=-1)

            # list_remove = []
            # for i in self.s_coords:
            #     remove_check = 0
            #     for j,coord in enumerate(node_coords): # removing nodes from surface mesh that are too close
            #         if np.linalg.norm(i-coord) < 1e-6:
            #             remove_check = 1
            #             break
            #     if remove_check == 0:
            #         name = "N{}".format(node_names_val)
            #         self.node_names.append(name)
            #         self.node_names_inter.append(name)
            #         node = Node(name,"Interior",i) # u_val is None bc interior node and not on line
            #         self.nodes[name] = node
            #         # node_coords.append(i)
            #         node_names_val += 1
            # self.s_coords = np.delete(self.s_coords,list_remove,axis=0)
            # n_nodes = len(node_coords)
            # node_coords = np.array(node_coords)

            # for i in self.v_names:
            #     vertex = self.vertices[i]
            #     name = "N{}".format(node_names_val)
            #     self.node_names.append(name)
            #     self.node_names_vert.append(name)
            #     node = Node(name,"Vertex",vertex.coord) # u_val is both 0 and 1 because it is a vertex
            #     self.nodes[name] = node
            #     # node_coords.append(vertex.coord)
            #     node_names_val += 1
            # line_point_dict,line_u_dict = [{},{}]
            # for i in self.l_names: # checks f more points than the default of 20 are specified
            #     line = self.lines[i]
            #     default_spline_vals = [20]
            #     for j in range(len(points_on_line_specification)):
            #         if line.id == points_on_line_specification[j][0]:
            #             # val = temp_spline_points.pop(l) # removes value from temporary list for less iterations
            #             default_spline_vals.append(points_on_line_specification[j][1])
            #             break
            #     default_spline_vals = np.max(default_spline_vals)
            #     u_vals = np.linspace(line.u_start,line.u_end,default_spline_vals) # end points are vertices
            #     # if line.ltype == "Discrete":
            #     coords = line.spline(u_vals)
            #     line_point_dict[i] = coords
            #     u_vals = u_vals[1:-1]
            #     coords = coords[:,1:-1]
                # if line.lbound_type == "Boundary":

                            # else:
                            #     break
                    # if shared_line == 1:
                    #     sorted_tuples.append(tuple2)
                    #     break
                # initial_line = self.lines[sorted_tuples[0][0]]
                # if start_end_dict[sorted_tuples[0]][0] == "u_start":
                #     initial_point = initial_line.u_end
                # elif start_end_dict[sorted_tuples[0]][0] == "u_end":
                #     initial_point = initial_line.u_start
                # else:
                #     raise ValueError("start and end tuple dictionary has wrong variable.")
                # uval1 = initial_point


                # covered_indices = [0]
                # uncovered_indices = list(range(0,n_tuples)) + [-1]
                # iteratable_indices = []
                # for i in uncovered_indices[:-1]: # cominatorial to order tuples
                #     tuple1 = connect_tuples[i]
                #     if tuple1 not in sorted_tuples:
                #         for j in uncovered_indices:
                #             if (j not in covered_indices):
                #                 iteratable_indices.append(j)
                #         uncovered_indices = iteratable_indices
                #         for j in iteratable_indices[1:]:
                #             tuple2 = connect_tuples[j]
                #             shared_line = 0
                #             k = 1 # for k in range(2):
                #             for l in range(2): # l = 0 
                #                 if tuple1[k] == tuple2[l]:
                #                     shared_line = 1
                #                     if l == 1:
                #                         new_tuple = (tuple2[1],tuple2[0])
                #                         connect_tuples[j] = new_tuple
                #                         sorted_tuples.append(new_tuple)
                #                     else:
                #                         sorted_tuples.append(tuple2)
                #                     covered_indices.append(j)
                #                     break
                #             if shared_line == 1:
                #                 break

                # sorted_tuples = [connect_tuples[0]]
                # n_tuples = len(connect_tuples)
                # for i in range(n_tuples): # cominatorial to order tuples
                #     tuple1 = connect_tuples[i]
                #     for j in list(range(1,n_tuples))+[-1]:
                #         tuple2 = connect_tuples[j]
                #         if (tuple2 not in sorted_tuples[1:]) and (tuple1 != tuple2):
                #             shared_line = 0
                #             k = 1 # for k in range(2):
                #             for l in range(2): # l = 0 
                #                 if tuple1[k] == tuple2[l]:
                #                     shared_line = 1
                #                     if l == 1:
                #                         new_tuple = (tuple2[1],tuple2[0])
                #                         connect_tuples[j] = new_tuple
                #                         sorted_tuples.append(new_tuple)
                #                     sorted_tuples.append(tuple2)
                #                     break
                #             if shared_line == 1:
                #                 break
                # #### Creating gmsh splines
                # encountered_enclosure_groups = []
                # for j,l_name in enumerate(vertex.connect):
                #     # should never be more than 2 lines at 1 vertex within the same enclosure group
                #     # because solid would be hanging on by a thread so impractical.
                #     enc_group = self.lines[l_name].enclosure_group
                #     if enc_group not in encountered_enclosure_groups:
                #         encountered_enclosure_groups.append(enc_group)
                # for j in encountered_enclosure_groups:

            # total_list_connected_lines = [] # list of all previously enclosed surfaces
            # for i in self.l_names:
            #     line_connections = []
            #     local_connections = []
            #     while

            #         total_list_connected_lines

            # created_geoaddpoints_names,geoaddpoints_dict = [[],{}]
                # l_points = []
                # if line.lbound_type == "Boundary":
                    # for j in line.connect:
                    #     if j not in created_geoaddpoints_names:
                    #         vertex = self.vertices[j]
                    #         geoaddpoints_dict[j] = gmsh.model.geo.addPoint(x=vertex.coord[0],y=vertex.coord[1],meshSize=lc)
                    #         created_geoaddpoints_names.append(j)
                    #     l_points.append(geoaddpoints_dict[j])

            # conv_hull = ConvexHull(node_coords)
            # boundary_inds = conv_hull.vertices
            # boundary_coords = node_coords[boundary_inds]
            # internal_indices = np.setdiff1d(np.arange(n_nodes), boundary_inds)
            # internal_points = node_coords[internal_indices]

            # gmsh.initialize()
            # gmsh.model.add("UnorderedPointsMesh")
            # lc = 1.0 # characteristic length

            # gmsh_boundary_tags = []
            # for pt in boundary_coords:
            #     tag = gmsh.model.geo.addPoint(pt[0], pt[1], 0.0, lc)
            #     gmsh_boundary_tags.append(tag)

            # gmsh_line_tags = []
            # num_boundary_pts = len(gmsh_boundary_tags)
            # for i in range(num_boundary_pts):
            #     pt1 = gmsh_boundary_tags[i]
            #     pt2 = gmsh_boundary_tags[(i + 1) % num_boundary_pts]  # Loop back to the first point
            #     line_tag = gmsh.model.geo.addLine(pt1, pt2)
            #     gmsh_line_tags.append(line_tag)
            # line_loop = gmsh.model.geo.addCurveLoop(gmsh_line_tags)
            # surface = gmsh.model.geo.addPlaneSurface([line_loop])

            # gmsh_internal_tags = []
            # for pt in internal_points:
            #     tag = gmsh.model.geo.addPoint(pt[0], pt[1], 0.0, lc)
            #     gmsh_internal_tags.append(tag)

            # gmsh.model.geo.synchronize()

            # gmsh.model.mesh.embed(0, gmsh_internal_tags, 2, surface)

            # gmsh.model.mesh.generate(2)
            # gmsh.write("finished_mesh.msh")

            # gmsh.fltk.run()
            # gmsh.finalize()

            # # covered_nodes = []
            # indices_list = [0,1,2]
            # for i in range(n_nodes): # This loop assigns the connectivity to each node
            #     local_connect = self.connectivity[i,:]
            #     # specific_node_id = self.nodes[self.node_names[local_connect[0]]].id
            #     for j,prim_node in enumerate(local_connect):
            #         name = self.node_names[prim_node]
            #         node = self.nodes[name]
            #         for k in indices_list[:j] + indices_list[j+1:]:
            #             other_node = self.nodes[self.node_names[local_connect[k]]]
            #             if (name not in other_node.connect):
            #                 other_node.connect.append(name)
            # for i in range(n_nodes):
            #     local_connect = self.connectivity[i,:]
            #     for j in local_connect:
            #         name = self.node_names[j]
            #         node = self.nodes[name]