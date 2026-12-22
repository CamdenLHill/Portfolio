# MEEN-672: Surface Class
# 10_27_2026
# Camden L. Hill

# from pathlib import Path
import csv

from hashlib import sha256
import pickle
import base64
from time import perf_counter

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import make_splprep
from scipy.optimize import minimize_scalar
from sympy import diff,lambdify,simplify,Matrix,symbols,Pow,log # ,zeros,integrate,solve,Eq,sympify,S,solveset,expand,log,symbols # ,ones,

from Vertex_Class import Vertex
from Line_Class import Line

class Surface:
    def __init__(self,used_symbols,line_equations,initial_expected_domain,line_enclosure_group,SCRIPT_DIR): # ,surface_normal_direction):#,surface_id
        """
        Creating the control plane by creating and assigning a series of lines.
        """
        self.initial_time = perf_counter()
        self.start_time = self.initial_time
        self.n_l = len(line_equations)
        self.used_symbols = used_symbols
        for i in used_symbols: # set symbols as part of class instead of global variable
            setattr(self,str(i),i)
        
        self.l_names = ["L{}".format(i) for i in range(1,self.n_l+1)]
        self.l_disc_names_surface = []
        self.l_cont_names_surface = []
        self.lines = {}
        self.v_names_surface = []
        self.v_cont_names_surface = []
        self.v_disc_names_surface = []
        self.vertices_surface = {}
        self.enc_group_names = [] # "0","1",etc
        self.enc_lgroups_dict = {} # "0":["L1","L2",etc],"etc":[etc]

        for i,name in enumerate(self.l_names):
            l_encl_name = line_enclosure_group[i]
            if l_encl_name not in self.enc_group_names:
                self.enc_lgroups_dict[l_encl_name] = [name]
                self.enc_group_names.append(l_encl_name)
            else:
                self.enc_lgroups_dict[l_encl_name].append(name)
            self.lines[name] = Line(name,self.used_symbols,line_equations[i],l_encl_name)

        self.x_min,self.x_max,self.y_min,self.y_max = [initial_expected_domain[0][0],initial_expected_domain[0][1],
                                                       initial_expected_domain[1][0],initial_expected_domain[1][1]]
        
        self.working_directory = SCRIPT_DIR
        self.end_time = perf_counter()
        self.print_time()
        print(">    Initialized Surface Class\n")

    def generate_all_intercept_vertices(self,line_vertex_intersections,save_state="yes"):
        self.start_time = perf_counter()
        #### Insert save state
        self.line_vertex_intersections = line_vertex_intersections
        ####
        initial_time,start_time,end_time = (self.initial_time,self.start_time,self.end_time) # copies instead of assigning
        del self.initial_time,self.start_time,self.end_time  # have to delete times stamps because randomizes hash
        unique_state_hash = sha256(pickle.dumps(tuple(sorted(vars(self).items())),protocol=5)) # sha256(str(pickle.dumps(self.__dict__)).encode("utf-8"))
        # print(tuple(sorted(vars(self).items())))
        # for i in self.l_names:
        #     print(tuple(sorted(vars(self.lines[i]).items())))
        # for i in self.v_names_surface:
        #     print(tuple(sorted(vars(self.vertices_surface[i]).items())))
        file_path = self.working_directory / "SaveState_1_Vertices_{}.csv".format(unique_state_hash.hexdigest())
        if (file_path.is_file() != True) or (save_state != "yes"):
        ######################################################################
            vname_ind = 1
            for i,connectivity in enumerate(self.line_vertex_intersections): # for i in range(self.n_s): # each surface
                n_connectivity = len(connectivity) - 1
                if n_connectivity < 1:
                    # line_type = "Continuous"
                    raise ValueError("Fewer than 1 line provided for connectivity.")
                else: # n_connectivity > 2: # only three planes are required to specify vertex even if others are connected to it
                    lines = [self.lines[j] for j in connectivity[:-1]]
                    if n_connectivity > 1:
                        line_type = "Discrete"
                    else:
                        line_type = "Continuous"
                Jinvlambd_F_vect,Jinvlambd_F_vect_eq = self.jacobian_newt_prep(lines[:n_connectivity])
                found_points = [self.newton_raphson(Jinvlambd_F_vect,Jinvlambd_F_vect_eq)]
                if (line_type == "Discrete"):
                    expected_num_points = connectivity[-1]
                    if (expected_num_points > 1): # expected points of intersection GREATER THAN 1
                        rng = np.random.default_rng(seed=42)
                        found_points_val = 1
                        low_val,high_val = [np.min([self.x_min,self.y_min]),np.min([self.x_max,self.y_max])]
                        for j in range(30*expected_num_points):
                            random_vect = rng.uniform(low=low_val,high=high_val, size=(2,1))
                            approx_point = self.newton_raphson(Jinvlambd_F_vect,Jinvlambd_F_vect_eq,init_vect=random_vect)
                            for k in found_points:
                                if np.sum(np.abs(k-approx_point)) < 1e-8: # matches existing point
                                    break
                                else:
                                    found_points_val += 1
                                    found_points.append(approx_point)
                            if found_points_val == expected_num_points:
                                break
                        if found_points_val < expected_num_points:
                            raise ValueError("Couldn't find other intersection points after numerous iterations. Reevaluate intersect equations")
                for j in found_points:
                    vname = "V{}".format(vname_ind)
                    self.v_names_surface.append(vname)
                    vertex = Vertex(vname,line_type,lines[0].enclosure_group,connectivity[:-1],j) # numpy array (was tuple)
                    self.vertices_surface[vname] = vertex
                    for k in connectivity[:-1]:  # each line in the connectivity tuple
                        line = self.lines[k]
                        # for k in connectivity.copy().pop(connectivity.index(j)):
                        #     if k not in line.s_connect:
                        #         line.l_connect.append(k)
                        if line_type == "Continuous":
                            if vname not in self.v_cont_names_surface:
                                self.v_cont_names_surface.append(vname) # gives name of vertex to surface
                        else: # line_type == "Discrete":
                            if vname not in self.v_disc_names_surface:
                                self.v_disc_names_surface.append(vname) # gives name of vertex to surface
                        if vname not in line.connect:
                            line.connect.append(vname) # gives name of vertex to line
                        self.vertices_surface[vname] = vertex
                    vname_ind += 1
            verts = []
            for i in self.v_names_surface:
                verts.append(self.vertices_surface[i].coord)
            self.vert_coords,self.xvals_vert,self.yvals_vert = self.volume_bounds(verts)
            self.write_state(file_path,initial_time,start_time,end_time)
        else:
            self.initial_time,self.start_time,self.end_time = (initial_time,start_time,end_time)
            self.read_state(file_path)
        ######################################################################
        self.end_time = perf_counter()
        self.print_time()
        print(">    Loaded Save: {}".format(not((file_path.is_file() != True) or (save_state != "yes"))))
        print(">    Found Vertices On All Discrete & Continuous Lines\n")

    def generate_all_lines(self,pinball_scale_factor,spline_points,save_state="yes"):
        self.start_time = perf_counter()
        initial_time,start_time,end_time = (self.initial_time,self.start_time,self.end_time) # copies instead of assigning
        del self.initial_time,self.start_time,self.end_time  # have to delete times stamps because randomizes hash
        unique_state_hash = sha256(pickle.dumps(tuple(sorted(vars(self).items())),protocol=5)) # sha256(str(pickle.dumps(self.__dict__)).encode("utf-8"))
        # print(tuple(sorted(vars(self).items())))
        # for i in self.l_names:
        #     print(tuple(sorted(vars(self.lines[i]).items())))
        # for i in self.v_names_surface:
        #     print(tuple(sorted(vars(self.vertices_surface[i]).items())))
        file_path = self.working_directory / "SaveState_2_Lines_{}.csv".format(unique_state_hash.hexdigest())
        if (file_path.is_file() != True) or (save_state != "yes"):
            def calc_line_path_method(self,line,points,n_spline_points,n_refit_spline,line_equation=None): #  # n_spline_points: minimum 5 points, n_refit_points: maximum 8
                # Pseudo-inverse # should only require one Newton-Raphson iteration (It doesn't. Requires a lot more)
                # def reverse_spline_u(u_val):
                #     spline_coord = np.array(spline(u_val)).squeeze()
                #     return np.sum((spline_coord - coord) ** 2)
                Jinvlambd_F_vect,Jinvlambd_F_vect_eq = self.jacobian_newt_prep(line) # line = list
                curved_points = [points[0].coord]
                rng = np.random.default_rng(seed=42)
                if len(points) == 1: #### Continuous Line # slightly more expensive but more worthwhile for continuous lines
                    unit_vector = curved_points[0] + (rng.uniform(low=-1,high=1, size=(2,)) * self.pinball_radius_vector_mag)
                    curved_points.append(self.newton_raphson(Jinvlambd_F_vect,Jinvlambd_F_vect_eq,init_vect=unit_vector))
                    unit_vector = curved_points[1]-curved_points[0]
                    unit_vector = curved_points[1] + ((unit_vector)/np.linalg.norm(unit_vector))*(rng.uniform(low=0,high=1, size=(2,)) * self.pinball_radius_vector_mag) # curved_points[k-1] + (curved_points[k-1]-curved_points[k-2]) + (rng.uniform(low=-1,high=1, size=(3,)) * self.pinball_radius_vector_mag) # (curved_points[k-1]-curved_points[k-2])/np.linalg.norm(curved_points[k-1]-curved_points[k-2])
                    curved_points.append(self.newton_raphson(Jinvlambd_F_vect,Jinvlambd_F_vect_eq,init_vect=unit_vector))# +(unit_vector*self.pinball_radius_vector_mag)))
                    for k in range(3,5): # weighted average direction of previous two vectors
                        unit_vector = curved_points[k-1] - (0.5*(curved_points[k-2] + curved_points[k-3]))
                        unit_vector = curved_points[k-1] + ((unit_vector)/np.linalg.norm(unit_vector))*(rng.uniform(low=0,high=1, size=(2,)) * self.pinball_radius_vector_mag) # curved_points[k-1] + (curved_points[k-1]-curved_points[k-2]) + (rng.uniform(low=-1,high=1, size=(3,)) * self.pinball_radius_vector_mag) # (curved_points[k-1]-curved_points[k-2])/np.linalg.norm(curved_points[k-1]-curved_points[k-2])
                        curved_points.append(self.newton_raphson(Jinvlambd_F_vect,Jinvlambd_F_vect_eq,init_vect=unit_vector))# +(unit_vector*self.pinball_radius_vector_mag)))
                    for k in range(5,n_spline_points): # weighted average direction of previous two vectors
                        unit_vector = curved_points[k-1] - (0.25*(curved_points[k-2] + curved_points[k-3] + curved_points[k-4] + curved_points[k-5]))
                        unit_vector = curved_points[k-1] + ((unit_vector)/np.linalg.norm(unit_vector))*(rng.uniform(low=0,high=1, size=(2,)) * self.pinball_radius_vector_mag) # curved_points[k-1] + (curved_points[k-1]-curved_points[k-2]) + (rng.uniform(low=-1,high=1, size=(3,)) * self.pinball_radius_vector_mag) # (curved_points[k-1]-curved_points[k-2])/np.linalg.norm(curved_points[k-1]-curved_points[k-2])
                        curved_points.append(self.newton_raphson(Jinvlambd_F_vect,Jinvlambd_F_vect_eq,init_vect=unit_vector))# +(unit_vector*self.pinball_radius_vector_mag)))
                elif len(points) == 2: #### Discrete Line
                    if line_equation != None:
                        spline_vals_4_int = spline_vals // 4
                        spline_vals_4_rem = spline_vals % 4
                        bins = [spline_vals_4_int for i in range(3)]
                        bins[1] *= 2
                        for i in range(spline_vals_4_rem):
                            bins[i] += 1
                        uvals = np.vstack([np.linspace(0,0.25,bins[0]+1).reshape([bins[0]+1,1])[:-1],
                                           np.linspace(0.25,0.75,bins[1]+1).reshape([bins[1]+1,1])[:-1],
                                           np.linspace(0.75,1,bins[2]).reshape([bins[2],1])]).flatten()[1:-1] # straight line goes from 0-1
                        straight_line_points = line_equation[0] + (np.outer(uvals,line_equation[1]))
                        perp_dir_vect = np.array([line_equation[1][1],line_equation[1][0]])/np.linalg.norm(line_equation[1])
                        randomized_dir_vect = np.outer(np.array([1 if j == 0 else -1 for j in [i % 2 for i in range(spline_vals-2)]]),perp_dir_vect) # rng.choice([-1,1],size=(spline_vals-2,))
                        max_magnitude = (((self.x_max-self.x_min)**2) + ((self.y_max-self.y_min)**2))**0.5 # farthest hypotenuse is at 45 degrees
                        randomized_dir_vect = randomized_dir_vect * max_magnitude
                        new_straight_line_points = randomized_dir_vect + straight_line_points # points (OUTSIDE BOUNDING BOX) perendicular to line
                    else:
                        raise ValueError("straight line equation should have been passed into function")
                    for l in range(spline_vals-2): # uvals:# range(1,self.line_interpolation_points-1):
                        curved_points.append(self.newton_raphson(Jinvlambd_F_vect,Jinvlambd_F_vect_eq,init_vect=new_straight_line_points[l]))# =line_equation(l)))
                    curved_points.append(points[-1].coord) # appends last point
                    ##### Removed this because there is no way to bound u after randomly creating points outside of the straight line domain
                    ##### that also works for highly curved functions. Helped a bit but new algorithm is robust enough that it doesn't need it.
                    # ordered_points = self.order_coordinates(np.array(curved_points),n_ind1_add=n_refit_spline,l_name=line[0].id)
                    # curved_points = list(ordered_points)
                    # for k in range(5,n_spline_points): # weighted average direction of previous two vectors
                    #     unit_vector = curved_points[k-1] - (0.25*(curved_points[k-2] + curved_points[k-3] + curved_points[k-4] + curved_points[k-5]))
                    #     unit_vector = curved_points[k-1] + ((unit_vector)/np.linalg.norm(unit_vector))*(rng.uniform(low=0,high=1, size=(2,)) * self.pinball_radius_vector_mag) # curved_points[k-1] + (curved_points[k-1]-curved_points[k-2]) + (rng.uniform(low=-1,high=1, size=(3,)) * self.pinball_radius_vector_mag) # (curved_points[k-1]-curved_points[k-2])/np.linalg.norm(curved_points[k-1]-curved_points[k-2])
                    #     curved_points.append(self.newton_raphson(Jinvlambd_F_vect,Jinvlambd_F_vect_eq,init_vect=unit_vector))# +(unit_vector*self.pinball_radius_vector_mag)))
                else:
                    raise IndexError("Passed more line objects into function than needed")
                curved_points = np.array(curved_points)
                ordered_points = self.order_coordinates(curved_points,n_ind1_add=n_refit_spline,l_name=line[0].id) # [i.T.flatten() for i in curved_points]
                # fig, ax = plt.subplots()
                # ax.plot(curved_points[:,0],curved_points[:,1],color="red",linewidth=2)
                # ax.plot(ordered_points[:,0],ordered_points[:,1],color="blue",linewidth=2)
                # scat = ax.scatter(curved_points[:,0], curved_points[:,1], c="purple",s=20)
                # plt.grid()
                # plt.show()
                for i in range(n_refit_spline): # number of times spline is fit, used to approximate new points, and then refit spline.
                    n_new_points = round(((11-1-i)/11)*n_spline_points)
                    if len(points) == 1:
                        # n_new_points = round(((11-1-i)/11)*n_spline_points)
                        ordered_points = np.vstack([ordered_points,points[-1].coord])
                        spline, u = make_splprep(x=ordered_points.T, bc_type="periodic",s=1e-3)
                        u_start,u_end = [u[0],u[-1]] # u_start,u_end = [u[0]-0.1,u[-1]+0.1]
                        uvals = np.linspace(u_start,u_end,n_new_points)[1:-1]# ,n_spline_points + 1 - i)[1:-1]
                        spline_eval_points = spline(uvals).T
                        new_points = np.array([self.newton_raphson(Jinvlambd_F_vect,Jinvlambd_F_vect_eq,init_vect=spline_eval_points[j,:]) for j in range(n_new_points-2)])
                        ordered_points = self.order_coordinates(np.vstack([ordered_points,new_points]),n_ind1_add=n_refit_spline,l_name=line[0].id) # wasn't evaluating using newton raphson again. massive long standing error uhh
                    else:
                        # n_new_points = n_spline_points*(i+2)
                        spline, u = make_splprep(x=ordered_points.T, bc_type="not-a-knot",s=1e-3)
                        u_start,u_end = [u[0],u[-1]]
                        # if line[0].id == "L5":
                        #     uvals = np.linspace(u_start,u_end,101)
                        #     temp_array = spline(uvals)
                        #     fig, ax = plt.subplots()
                        #     ax.plot(temp_array[0,:],temp_array[1,:],color="blue",linewidth=2)
                        #     plt.grid()
                        #     plt.show()
                        #     print()
                        uvals = rng.uniform(u_start,u_end,size=(n_new_points,)) # np.linspace(u_start,u_end,n_new_points)[1:-1]# ,n_spline_points + 1 - i)[1:-1]
                        spline_eval_points = spline(uvals).T
                        new_points = np.array([self.newton_raphson(Jinvlambd_F_vect,Jinvlambd_F_vect_eq,init_vect=spline_eval_points[j,:]) for j in range(n_new_points-2)])
                        ordered_points = self.order_coordinates(np.vstack([ordered_points,new_points]),n_ind1_add=n_refit_spline,l_name=line[0].id) # wasn't evaluating using newton raphson again. massive long standing error uhh
                    # if n_refit_spline > 2:
                    #     fig, ax = plt.subplots()
                    #     ax.scatter(ordered_points[:,0],ordered_points[:,1],color="blue")# ,linewidth=2)
                    #     scat = ax.scatter(spline_eval_points[:,0], spline_eval_points[:,1], c="orange",s=40)
                    #     plt.grid()
                    #     plt.show()
                if len(points) == 1:
                    ordered_points = np.vstack([ordered_points,points[-1].coord])
                    spline, u = make_splprep(x=ordered_points.T, bc_type="periodic",s=1e-3)
                    u_start,u_end = [u[0],u[-1]] # u_start,u_end = [u[0]-0.1,u[-1]+0.1]
                else:
                    spline, u = make_splprep(x=ordered_points.T, bc_type="not-a-knot",s=1e-3)
                    u_start,u_end = [u[0],u[-1]]
                    # coord = points[0].coord
                    # u_start = minimize_scalar(reverse_spline_u,bounds=(u_start-0.1,u_end+0.1),method='bounded').x
                    # coord = points[1].coord
                    # u_end = minimize_scalar(reverse_spline_u,bounds=(u_start-0.1,u_end+0.1),method='bounded').x
                    # if line[0].id == "L5":
                    #     print()
                for i in range(len(points)):
                    spline_val_start = spline(u_start)
                    # spline_val_end = spline(u_end)
                    if np.sum(np.abs(spline_val_start - points[i].coord)) < 1e-6: # should be identical but no reason to not check
                        points[i].u_dict[line[0].id] = u_start# spline_val_start
                    else: # np.sum(np.abs(spline_val_end - points[i].coord)) < 1e-6: # should be identical but no reason to not check
                        points[i].u_dict[line[0].id] = u_end#spline_val_end
                    
                return spline,u_start,u_end,ordered_points

            ######################################
            self.pinball_scale_factor = pinball_scale_factor
            self.line_interpolation_points = spline_points
            ######################################
            self.pinball_radius_vector = self.pinball_scale_factor*self.pinball_radius_vector
            self.pinball_radius_vector_mag = self.pinball_scale_factor*self.pinball_radius_vector_mag
            # u = symbols("u",real=True)
            for i in range(self.n_l):
                line = self.lines[self.l_names[i]]
                n_connect = len(line.connect)
                spline_vals = [12]
                refit_vals = [2]
                for j in range(len(spline_points)):
                    if line.id == spline_points[j][0]:
                        # val = temp_spline_points.pop(l) # removes value from temporary list for less iterations
                        spline_vals.append(spline_points[j][1])
                        refit_vals.append(spline_points[j][2])
                        break
                spline_vals = np.max(spline_vals)
                refit_vals = np.max(refit_vals)
                if n_connect > 1: # Discrete line
                    for j in range(n_connect-1): # combinatorial tree
                        for k in range(j+1,n_connect):
                            coord1,coord2 = [self.vertices_surface[line.connect[j]].coord,self.vertices_surface[line.connect[k]].coord]
                            if not np.array_equal(coord1,coord2):
                                ##### components to create straight line equation.
                                line_equation = [coord2,coord1 - coord2] # start point and slope
                                # line_equation = lambdify(u,Matrix([simplify(coord2[l] + (u*(coord1[l] - coord2[l]))) for l in range(2)]),modules="numpy") # draws straight line between poitns
                                spline,u_start,u_end,coords = calc_line_path_method(self,[line],[self.vertices_surface[line.connect[j]],self.vertices_surface[line.connect[k]]],spline_vals,refit_vals,line_equation=line_equation)
                                break
                        if not np.array_equal(coord1,coord2):
                            break
                    # spline, u = make_splprep(x=ordered_points.T, s=1e-2) # s: error, upper bound: nest=int(0.5*len(lines[key]))
                    line.ltype = "Discrete"
                    self.l_disc_names_surface.append(self.l_names[i])
                else: # continuous point
                    spline,u_start,u_end,coords = calc_line_path_method(self,[line],[self.vertices_surface[line.connect[0]]],n_spline_points=spline_vals,n_refit_spline=refit_vals) # already just shared connectivity
                    # ordered_points = np.vstack([ordered_points,ordered_points[0,:]]).T
                    # spline, u = make_splprep(x=ordered_points.T, bc_type="periodic",s=1e-2) # s: error, upper bound: nest=int(0.5*len(lines[key])), bc_type="periodic"
                    line.ltype = "Continuous"
                    self.l_cont_names_surface.append(self.l_names[i])
                line.spline = spline
                line.u_start = u_start
                line.u_end = u_end
                # line.coords = coords
            ######
            self.write_state(file_path,initial_time,start_time,end_time)
        else:
            self.initial_time,self.start_time,self.end_time = (initial_time,start_time,end_time)
            self.read_state(file_path)
        ######################################################################
        self.end_time = perf_counter()
        self.print_time()
        print(">    Loaded Save: {}".format(not((file_path.is_file() != True) or (save_state != "yes"))))
        print(">    Created & Assigned All Line Objects\n")

    def create_surface_mesh(self,linear_density,line_normal_directions,cut_extrude_grouping,density_type=None,randomness=0.005,save_state="yes"):
        self.start_time = perf_counter()
        #### Insert save state
        self.cut_extrude_grouping = cut_extrude_grouping
        self.line_normal_directions = line_normal_directions
        self.linear_density = linear_density # inserting these so that whenever these change a new volume mesh is created
        self.density_type = density_type
        self.randomness = randomness
        ####
        initial_time,start_time,end_time = (self.initial_time,self.start_time,self.end_time) # copies instead of assigning
        temp_lines,temp_vertices = [self.lines,self.vertices_surface]
        del self.initial_time,self.start_time,self.end_time,self.lines,self.vertices_surface  # have to delete times stamps because randomizes hash
        unique_state_hash = sha256(pickle.dumps(tuple(sorted(vars(self).items())),protocol=5))# sha256(pickle.dumps(tuple(sorted(vars(self).items())),protocol=5)) # sha256(str(pickle.dumps(self.__dict__)).encode("utf-8"))
        self.lines,self.vertices_surface = [temp_lines,temp_vertices]
        # print(tuple(sorted(vars(self).items())))
        # for i in self.l_names:
        #     print(tuple(sorted(vars(self.lines[i]).items())))
        # for i in self.v_names_surface:
        #     print(tuple(sorted(vars(self.vertices_surface[i]).items())))
        file_path = self.working_directory / "SaveState_3_FirstMesh_{}.csv".format(unique_state_hash.hexdigest())
        if (file_path.is_file() != True) or (save_state != "yes"):
            if density_type == None:
                density_type = [1,1]
            density_type = np.array(density_type)
            density_type = density_type/np.linalg.norm(density_type)
            line_points = np.array([[],[]])
            for i in [self.l_names]: # self.l_cont_names_surface,self.l_disc_names_surface
                for lname in i: #### sets new volume bounds with line information
                    line = self.lines[lname]
                    n_uvals = 101
                    uvals = np.linspace(line.u_start,line.u_end,n_uvals)
                    line_points = np.hstack([line_points,line.spline(uvals)]) # spline_vals
            line_points = line_points.T
            self.volume_bounds(line_points) # not assigning to value bc don't need points
            n_directions = list(np.round(linear_density*(density_type / np.min(density_type)))) # n_points * density_normalized
            n_directions = [int(i) for i in n_directions]
            self.n_directions_density = n_directions
            low_pinball = -self.pinball_radius_vector_mag*(randomness)
            high_pinball = -low_pinball
            delta_x,delta_y = [(self.x_max-self.x_min)/n_directions[0], (self.y_max-self.y_min)/n_directions[1]]
            xvals,yvals = [np.linspace(self.x_min + (0.1*delta_x),self.x_max - (0.1*delta_x),n_directions[0]),
                           np.linspace(self.y_min + (0.1*delta_y),self.y_max - (0.1*delta_y),n_directions[1])]
            points = []
            rng = np.random.default_rng(seed=42)
            for i in range(n_directions[0]): # creates mesh over entire domain
                for j in range(n_directions[1]):
                    points.append(np.array([xvals[i],yvals[j]]) + rng.uniform(low=low_pinball,high=high_pinball, size=(2,)))
            for i in self.l_names: #### Creating shift of geometry in primary directions to add to points to improve edge topology
                line = self.lines[i]
                spline_vals = line.spline(np.linspace(line.u_start,line.u_end,2*max(n_directions[0],n_directions[1])))
                points.extend(list(np.array([spline_vals[0]+1e-10,spline_vals[1]]).T))
                points.extend(list(np.array([spline_vals[0]-1e-10,spline_vals[1]]).T))
                points.extend(list(np.array([spline_vals[0],spline_vals[1]+1e-10]).T))
                points.extend(list(np.array([spline_vals[0],spline_vals[1]-1e-10]).T))
            points = np.array(points)
            normal_signs = {} # should end up matching the number of lines and be in the same order
            for i in self.l_names: # should already be in order
                check = 0
                for j in self.line_normal_directions: # now true or false not 1 or -1 anymore
                    if j[0] == i:
                        normal_signs[j[0]] = j[1]
                        check = 1
                        break
                if check == 0:
                    normal_signs[i] = 1
            for enc_name in self.enc_group_names:
                l_cut_extrude = self.cut_extrude_grouping[enc_name] # boolean
                # list_remove = []
                # n_l = len(self.enc_lgroups_dict[enc_name])
                l_eq_evals = []
                for l_name in self.enc_lgroups_dict[enc_name]: # by default, finding values inside shape
                    l_eq = lambdify((self.x,self.y),self.lines[l_name].l_eq,modules="numpy")
                    eval_points = l_eq(*points.T)
                    point_signs = np.signbit(eval_points) # True if -, False if +
                    l_sign = normal_signs[l_name]  # boolean
                    if l_sign == True:
                        l_eq_evals.append(~point_signs)
                    elif l_sign == False:
                        l_eq_evals.append(point_signs)
                    elif l_sign != False:
                        raise ValueError("line_normal_directions contains non-boolean")
                fall_in_boundary = np.logical_and.reduce(l_eq_evals) # (l_eq_evals == l_eq_evals[0]).all(axis=0)
                if l_cut_extrude == True:
                    fall_in_boundary = ~fall_in_boundary
                elif l_cut_extrude != False:
                    raise ValueError("cut_extrude_grouping contains non-boolean.")
                list_remove = np.flatnonzero(fall_in_boundary)
                points = np.delete(points,list_remove,axis=0)
            self.s_coords = points
            self.write_state(file_path,initial_time,start_time,end_time)
        else:
            self.initial_time,self.start_time,self.end_time = (initial_time,start_time,end_time)
            self.read_state(file_path)
        ######################################################################
        self.end_time = perf_counter()
        self.print_time()
        print(">    Loaded Save: {}".format(not((file_path.is_file() != True) or (save_state != "yes"))))
        print(">    Found Vertices on All Discrete & Continuous Lines\n")

    def order_coordinates(self,points,n_ind1_add=2,l_name=None): # points = np.array
        def cone_iterations(p_num,previous_vector,sorted_vectors,order_points,full_sort="yes"): # p_num = num points looking into the future
            if full_sort == "yes":
                #### Sort according to Euclidean Distance
                d_vects = sorted_vectors - order_points[-1] # unsorted
                distances = np.linalg.norm(d_vects, axis=1)
                sorted_indices = np.argsort(distances)
                sorted_vectors = sorted_vectors[sorted_indices]
                sorted_indices = sorted_indices[:p_num]
            else: #full_sort == "no":
                d_vects = sorted_vectors[:p_num] - order_points[-1] # unsorted
                distances = np.linalg.norm(d_vects, axis=1)
                sorted_indices = np.argsort(distances)
                sorted_vectors[:p_num] = sorted_vectors[:p_num][sorted_indices]

            #### If theta lies within quadrant 1 & 4
            d_vects = d_vects[sorted_indices] # sorted
            distances = distances[sorted_indices] # sorted
            dot_vects = np.dot(d_vects,previous_vector) # sorted #[sorted_indices]
            check_sign = ~np.signbit(dot_vects) # sorted
            new_sorted_indices = sorted_indices[check_sign] # sorted # True if in quadrant 1 or 4
            n_sorted_indices = len(new_sorted_indices)
            if n_sorted_indices == 1: # Weak Condition: -90 degrees to +90 degrees (more likely to occur than 0)
                ind_remove = np.argmax(sorted_indices == new_sorted_indices[0])
                full_sort = "yes"
            elif n_sorted_indices == 0: # NO Weak Condition Fulfilled
                ind_remove = 0
                full_sort = "no"
            else: # Focused Condition: -cone_angle to +cone_angle
                # d_vects = d_vects[check_sign]
                distances = distances[check_sign]
                previous_vector_mag = np.linalg.norm(previous_vector)
                unit_vector_dot = dot_vects[check_sign] / (previous_vector_mag*distances) # sorted
                angle_sorted_indices = new_sorted_indices[np.logical_and.reduce([~np.signbit(unit_vector_dot),unit_vector_dot > cone_angle])]
                # angle_sorted_indices = angle_sorted_indices[sorted_vectors[angle_sorted_indices] > cone_angle]
                if len(angle_sorted_indices) == 0:
                    ind_remove = np.argmax(sorted_indices == new_sorted_indices[0])
                    full_sort = "yes"
                else:
                    ind_remove = np.argmax(sorted_indices == angle_sorted_indices[0])
                    full_sort = "yes"
            # if l_name == "L5":
            #     temp_array = np.array(order_points)
            #     fig, ax = plt.subplots()
            #     ax.plot(temp_array[:,0],temp_array[:,1],color="red",linewidth=2)
            #     scat = ax.scatter(temp_array[:,0],temp_array[:,1], c="purple",s=20)
            #     scat = ax.scatter(sorted_vectors[:p_num][:,0],sorted_vectors[:p_num][:,1], c="green",s=20)
            #     # scat = ax.scatter(sorted_vectors[new_sorted_indices][:,0],sorted_vectors[new_sorted_indices][:,1], c="orange",s=30)
            #     plt.grid()
            #     plt.show()
            #     print()
            order_points.append(sorted_vectors[ind_remove])
            sorted_vectors = np.delete(sorted_vectors,[ind_remove],axis=0)
            return sorted_vectors,order_points,full_sort

        ind_remove = []
        for i in range(points.shape[0]-1): #### combinatorial loop to REMOVE points 
            for j in range(i+1,points.shape[0]):
                val = np.linalg.norm(points[i,:] - points[j,:])
                if (val < 1e-12) or np.isnan(val):
                    ind_remove.append(j)
                    break
        ind_remove = list(set(ind_remove))
        points = np.delete(points,ind_remove,axis=0)
        # print(ind_remove)
        order_points = [points[0]]
        sorted_vectors = np.delete(points,[0],axis=0) # points[sorted_indices,columns].T # np.take_along_axis(points, sorted_indices[:, np.newaxis], axis=0) # points[sorted_indices,:]
        #### 1 Iteration
        distances = np.linalg.norm(sorted_vectors - order_points[-1], axis=1)
        sorted_indices = np.argsort(distances)
        sorted_vectors = sorted_vectors[sorted_indices]
        order_points.append(sorted_vectors[0])
        sorted_vectors = np.delete(sorted_vectors,[0],axis=0)

        ind1 = 1 + n_ind1_add #### constant# ind1 > ind2 number of next closest points compared
        cone_angle = 0.5 # (1/(2**0.5))
        n_iter = len(points)-2 # -2 for initial points #### (Wrong:) -1 for algorithm
        n_ind2_added = 8
        n_ind2_potential = round(0.4*n_iter)
        if n_ind2_potential > n_ind2_added:
            n_ind2_added = n_ind2_potential
        full_sort = "yes" # 3 # how many iterations it takes for the algorithm to sort all the points again
        #### backfill
        remaining_inds = n_iter - ind1 # first phase descending, constant, second phase descending to ind1 = 1
        # if n_iter <= 0: # 2 #### Should never really occur
        #     iter_list = [0,0,0]
        #     # order_points.append(sorted_vectors[-1])
        if (remaining_inds - n_ind2_added) <= 0:
            iter_list = [0,0,n_iter-1] # last iteration must have at least one point with algorithm
            ind1 = n_iter-1
        else: # if (remaining_inds - n_ind2_added) > 0:
            iter_list = [n_ind2_added-1,n_iter - ind1 - n_ind2_added,ind1]
            ind1 += n_ind2_added-1
            ind2 = ind1
        if len(points) != (sum(iter_list)+2+1): #len(order_points):
            raise ValueError("Unequal number of points. Iteration partititioning is incorrect.")

        previous_vector = order_points[-1]-order_points[-2] # order_points[-1]-order_points[-2] # a_vect
        sorted_vectors,order_points,full_sort = cone_iterations(ind1+1,previous_vector,sorted_vectors,order_points,full_sort)
        for i in range(iter_list[0]):
            previous_vector = order_points[-1]-(0.5*(order_points[-2] + order_points[-3])) # order_points[-1]-order_points[-2] # a_vect
            sorted_vectors,order_points,full_sort = cone_iterations(ind2,previous_vector,sorted_vectors,order_points,full_sort)
            ind1 -= 1
        for i in range(iter_list[1]):
            previous_vector = order_points[-1]-(0.5*(order_points[-2] + order_points[-3])) # order_points[-1]-order_points[-2] # a_vect
            sorted_vectors,order_points,full_sort = cone_iterations(ind1,previous_vector,sorted_vectors,order_points,full_sort)
            # temp_array = np.array(order_points)
            # fig, ax = plt.subplots()
            # ax.plot(temp_array[:,0],temp_array[:,1],color="red",linewidth=2)
            # scat = ax.scatter(temp_array[:,0],temp_array[:,1], c="purple",s=20)
            # scat = ax.scatter(sorted_vectors[:ind1][:,0],sorted_vectors[:ind1][:,1], c="green",s=20)
            # # scat = ax.scatter(sorted_vectors[:p_num][sorted_indices][:,0],sorted_vectors[:p_num][sorted_indices][:,1], c="orange",s=30)
            # plt.grid()
            # plt.show()
            # print()
        for i in range(iter_list[2]):
            previous_vector = order_points[-1]-(0.5*(order_points[-2] + order_points[-3])) # order_points[-1]-order_points[-2] # a_vect
            sorted_vectors,order_points,full_sort = cone_iterations(ind1,previous_vector,sorted_vectors,order_points,full_sort)
            ind1 -= 1
    
        return np.array(order_points)

    def jacobian_newt_prep(self,lines):
        n_lines = len(lines)
        # if n_lines < 2:
        #     raise ValueError("Fewer than 2 planes provided for connectivity.")
        J = Matrix([[lines[i].gradx,lines[i].grady] for i in range(n_lines)])
        F_vect = Matrix([[lines[i].l_eq] for i in range(n_lines)])
        if n_lines == 2:
            Jinv = J.inv()
        else: # Pseudo-inverse # should only require one Newton-Raphson iteration (It doesn't. Requires a lot more)
            # finds straight line to line and iterates until points lies on line
            JT = J.T
            Jinv = JT*((J*JT).inv())
        JF_function = Jinv*F_vect
        return lambdify((self.x,self.y,),JF_function,modules="numpy"), JF_function

    def newt_alg(self,Jinvlambd_F_vect,vect,total_iter,error,max_iter,convergence_function): # Newton-Raphson Algorithm in itself
        for i in range(max_iter):
            new_vect = vect - (Jinvlambd_F_vect(vect[0,0],vect[1,0]) * convergence_function(i)) #*rate_constant)
            error_val = np.sum(np.abs(new_vect - vect)) # abs(new_vect[0] - vect[0]) + abs(new_vect[1] - vect[1]) + abs(new_vect[2] - vect[2])
            total_iter += 1
            if error_val < error:
                # print("Final Iter {}\nvect\n{}\nerror = {}".format(total_iter,new_vect,error_val))
                break 
            vect = new_vect
            # print("Iter {}\nvect\n{}\nerror = {}".format(total_iter,new_vect,error_val))
        return vect, error_val, total_iter

    def newton_raphson(self,Jinvlambd_F_vect,Jinvlambd_F_vect_eq,init_vect=None,error=1e-12,max_iter=40,rate_constant=None):# rate_constant=None # 3D Newton-Raphson
        # Newton-Raphson container function that allows for variable rate_constants before calling algorithm itself
        #### Check if Jinvlamb_F_vect has functions that can produce imaginary numbers
        # sub_functions = Jinvlambd_F_vect_eq.atoms()
        # print(sub_functions)
        power_subsf = Jinvlambd_F_vect_eq.atoms(Pow)
        # imaginary_flag = 0
        dtype_for_newton_raphson = np.float64 # np.complex128
        for p in power_subsf:
            p_base = p.base
            if p_base.has(self.x) or p_base.has(self.y):
                exponent = p.exp
                if not ((exponent <= -1) or (exponent >= 1)):
                    rounded_inverse = round(1/exponent,8)
                    if (rounded_inverse % 2) == 0:
                        dtype_for_newton_raphson = np.complex128
        log_subsf = Jinvlambd_F_vect_eq.atoms(log)
        for l_term in log_subsf:
            terms_in_log = l_term.args[0]
            if terms_in_log.has(self.x) or terms_in_log.has(self.y):
                dtype_for_newton_raphson = np.complex128
        if isinstance(init_vect,np.ndarray):
            init_vect = init_vect.reshape(2,1).astype(dtype_for_newton_raphson)
            if np.isnan(init_vect).any():
                rng = np.random.default_rng(seed=42)
                init_vect = rng.uniform(low=np.min([self.x_min,self.y_min]),high=np.min([self.x_max,self.y_max]), size=(2,1)).astype(dtype_for_newton_raphson)
        else:
            init_vect = np.array([[1],[1]],dtype=dtype_for_newton_raphson)
        if rate_constant == None:
            val1 = 0.6
            rate_constant = (1/max_iter)*(np.log(val1/2))
            converge_fun = lambda x: (2*np.exp(rate_constant*x)) # Exponential: (2*np.exp(rate_constant*x)) Linear: 2 + (((val1-2)/max_iter)*x)
        else:
            val1 = rate_constant
            converge_fun = lambda x: rate_constant
        iterations = 0
        init_error = 2 # arbitrary just for replacement error comparison initialization
        for i in range(5): # try again if result is nan
            result_vect, result_err, result_iterations = self.newt_alg(Jinvlambd_F_vect,init_vect,iterations,error,max_iter*(i+1),converge_fun)
            if np.isnan(result_err) or np.isnan(result_vect).any():
                rng = np.random.default_rng(seed=42)
                rng.uniform(low=-1,high=1, size=(2,1))
                init_vect = init_vect + rng.uniform(low=-0.5,high=0.5, size=(2,1))
                for j in range(5):
                    if np.sum(np.isnan(Jinvlambd_F_vect(init_vect[0,0],init_vect[1,0]))) > 0:
                        init_vect = init_vect + rng.uniform(low=-1,high=1, size=(2,1))
                    else:
                        break
                result_err = init_error
            if result_err > error:
                # if np.sum(np.isnan(Jinvlambd_F_vect(init_vect[0,0],init_vect[1,0]))) > 0:
                ####### shuffle initialization vector
                rate_constant = (1/max_iter)*(np.log(0.5)) # val1/(4*val1)
                converge_fun = lambda x: ((val1)*np.exp(rate_constant*x))
                val1 *= 0.5
                iterations = result_iterations
                if result_err > init_error:
                    rng = np.random.default_rng(seed=42)
                    init_vect = rng.uniform(low=np.min([self.x_min,self.y_min]),high=np.min([self.x_max,self.y_max]), size=(2,1)).astype(dtype_for_newton_raphson)
                else:
                    init_vect = result_vect
                print("Repeat Iter {}\nvect\n{}\nerror = {}".format(result_iterations,result_vect, result_err))
            else:
                break
        if result_err > error: # set convergence parameter at ultra low value
            # print(result_vect,result_err)
            rate_constant = (1/(max_iter*20))*(np.log(1e-10/val1))
            converge_fun = lambda x: (val1*np.exp(rate_constant*x))
            result_vect, result_err, iterations = self.newt_alg(Jinvlambd_F_vect,result_vect,iterations,error,max_iter*6,converge_fun)
            # print(result_vect,result_err)
            if result_err > 1e-6: # Decent indication of convergence if less than 1e-6
                print("Repeat Iter {}\nvect\n{}\nerror = {}".format(iterations,result_vect, result_err))
                raise ValueError("Didn't Converge")
        if np.isnan(result_vect).any():
            raise TypeError("Newton Raphson is returning Nan and not catching it.")
        return result_vect.astype(np.float64).flatten() #, error, i+1

    def write_state(self,file_path,initial_time,start_time,end_time):
        with open(str(file_path), mode='w', encoding='utf-8') as file:
            plane_binary = pickle.dumps(tuple(sorted(vars(self).items()))) # pickle.dumps(self.__dict__)
            file.write(str(base64.b64encode(plane_binary).decode('utf-8')))
        self.initial_time,self.start_time,self.end_time = [initial_time,start_time,end_time]

    def read_state(self,file_path):
        with open(str(file_path), mode='r', encoding='utf-8') as file:
            reader = csv.reader(file)
            for row in reader:
                class_variable_dictionary = dict(pickle.loads(base64.b64decode(row[0].encode('utf-8')))) # loads in dictionary
                # del class_variable_dictionary["end_time"],class_variable_dictionary["start_time"],class_variable_dictionary["initial_time"]
                for key, value in class_variable_dictionary.items(): # assigns iterms
                    setattr(self, key, value)

    def volume_bounds(self,points):
        #### Takes a set of points and find the new volume's bounds
        points = np.array(points).T
        xvals,yvals = [points[0,:],points[1,:]]
        # self.xvals_vert = xvals
        # self.yvals_vert = yvals
        self.x_min,self.x_max,self.y_min,self.y_max = [np.min(xvals),np.max(xvals),np.min(yvals),np.max(yvals)]
        self.pinball_radius_vector = np.array([-self.x_min+self.x_max,-self.y_min+self.y_max])
        self.pinball_radius_vector_mag = np.linalg.norm(self.pinball_radius_vector)
        return points,xvals,yvals

    def print_time(self):
        print("Process Time: {:.4f} sec, Total Time: {:.4f} sec".format(self.end_time-self.start_time,self.end_time-self.initial_time))


#####################################  DEPRECATED  #########################################################################

        # break_val = 0
        # for i in range(1,1+n_ind2_added):
        #     cone_iterations(ind1+n_ind2_added)
        #     if (n_iter == i):
        #         break_val = 1
        #         break
        # if (break_val != 1):
        #     remaining_inds = n_iter-ind1
        #     if remaining_inds <
        #         for i in range(n_iter-ind1):
        #             if (n_iter == i):
        #                 break_val = 1
        #                 break
        # if ind1 > 2:
        # temp_array = np.array(order_points)
        # fig, ax = plt.subplots()
        # ax.plot(temp_array[:,0],temp_array[:,1],color="red",linewidth=2)
        # scat = ax.scatter(temp_array[:,0],temp_array[:,1], c="purple",s=20)
        # plt.grid()
        # plt.show()
        # print()

        # for i in range(n_iter-ind1):
        #     distances = np.linalg.norm(sorted_vectors[:ind1] - order_points[-1], axis=1)
        #     sorted_indices = np.argsort(distances)
        #     # sorted_vectors[:ind1] = sorted_vectors[:ind1][sorted_indices]
        #     # for j in range(1,ind+1):
        #     distances2 = np.linalg.norm(sorted_vectors[:ind1] - order_points[-2], axis=1) # vals closest to second index
        #     sorted_indices2 = np.argsort(distances2)# sorted_indices[:ind1][np.argsort(distances2)]
        #     if not np.array_equal(sorted_indices[:ind2], sorted_indices2[:ind2]):
        #         temp_array = np.array(order_points)
        #         fig, ax = plt.subplots()
        #         ax.plot(temp_array[:,0],temp_array[:,1],color="red",linewidth=2)
        #         scat = ax.scatter(temp_array[:,0],temp_array[:,1], c="purple",s=20)
        #         plt.grid()
        #         plt.show()
        #         next_point = sorted_vectors[sorted_indices2[ind2]] # sorted_vectors[0]
        #     else:
        #         next_point = sorted_vectors[sorted_indices[0]]
        #         # if not np.array_equal(sorted_indices[:ind2+1], sorted_indices2[:ind2+1]):
        #         #     next_point = sorted_vectors[sorted_indices[-1]]
        #         # else:
        #         #     raise ValueError("Identical Euclidean distance occurs twice.")
        #     # sorted_indices[1:ind2+1] = sorted_indices[1:ind2+1][np.argsort(distances2)]
        #     # sorted_vectors[:ind1] = sorted_vectors[:ind1][sorted_indices]
        #     order_points.append(next_point)
        #     sorted_vectors = np.delete(sorted_vectors,[0],axis=0)

        # # points = np.unique(points,axis=0)
        # ind_remove = []
        # for i in range(points.shape[0]-1): #### combinatorial loop to REMOVE points 
        #     for j in range(i+1,points.shape[0]):
        #         val = np.abs(np.sum(points[i,:] - points[j,:]))
        #         if (val < 1e-12) or np.isnan(val):
        #             ind_remove.append(j)
        #             break
        # ind_remove = list(set(ind_remove))
        # points = np.delete(points,ind_remove,axis=0)
        # # print(ind_remove)
        # order_points = [points[0]]
        # sorted_vectors = np.delete(points,[0],axis=0) # points[sorted_indices,columns].T # np.take_along_axis(points, sorted_indices[:, np.newaxis], axis=0) # points[sorted_indices,:]
        # #### 1 Iteration
        # distances = np.linalg.norm(sorted_vectors - order_points[-1], axis=1)
        # sorted_indices = np.argsort(distances)
        # sorted_vectors = sorted_vectors[sorted_indices]
        # order_points.append(sorted_vectors[0])
        # sorted_vectors = np.delete(sorted_vectors,[0],axis=0)
        # ind1,ind2 = [5,3] # number of next closest points compared
        # n_iter = len(points)-2
        # for i in range(n_iter-ind1):
        #     distances = np.linalg.norm(sorted_vectors[:ind1] - order_points[-1], axis=1)
        #     sorted_indices = np.argsort(distances)
        #     sorted_vectors[:ind1] = sorted_vectors[:ind1][sorted_indices]
        #     # for j in range(1,ind+1):
        #     distances2 = np.linalg.norm(sorted_vectors[1:ind2+1] - sorted_vectors[0], axis=1) # vals closest to second index
        #     sorted_indices[1:ind2+1] = sorted_indices[1:ind2+1][np.argsort(distances2)]
        #     sorted_vectors[:ind1] = sorted_vectors[:ind1][sorted_indices]
        #     order_points.append(sorted_vectors[0])
        #     sorted_vectors = np.delete(sorted_vectors,[0],axis=0)
        # for i in range(n_iter-ind1,n_iter):
        #     distances = np.linalg.norm(sorted_vectors - order_points[-1], axis=1)
        #     sorted_indices = np.argsort(distances)
        #     sorted_vectors = sorted_vectors[sorted_indices]
        #     sorted_vectors = sorted_vectors[sorted_indices]
        #     order_points.append(sorted_vectors[0])
        #     sorted_vectors = np.delete(sorted_vectors,[0],axis=0)
        # # continuous_lines_keys.append(point_num1.connect)
        # return np.array(order_points)

                    # if line_equation != None:
                    #     uvals = np.linspace(0,1,spline_vals)[1:-1]
                    #     straight_line_points = line_equation[0] + (uvals*line_equation[1])
                    #     for i in range(spline_vals):
                    #         ind_random = rng.choice([0,1])
                    #         tangent_vect = -1*line_equation[1][ind_random]
                    #         t_val_lower_x_bound
                    # else:
                    #     raise ValueError("straight line equation should have been passed into function")

            # for enc_name in self.enc_group_names:
            #     l_cut_extrude = self.cut_extrude_grouping[enc_name] # boolean
            #     for i,l_name in enumerate(self.enc_lgroups_dict[enc_name]):
            #         list_remove = []
            #         line = self.lines[l_name]
            #         l_eq = lambdify((self.x,self.y),line.l_eq,modules="numpy")
            #         temp_point_evals = l_eq(*points.T)
            #         point_signs = np.signbit(temp_point_evals)
            #         l_sign = normal_signs[l_name]  # boolean
            #         if l_cut_extrude == False: # cut
            #             if l_sign == True:
            #                 l_sign = False
            #             elif l_sign == False:
            #                 l_sign = True
            #             else:
            #                 raise ValueError("line_normal_directions contains non-boolean")
            #         elif l_cut_extrude != True:
            #             raise ValueError("cut_extrude_grouping contains non-boolean.")
            #         for j in range(len(temp_point_evals)):
            #             if l_sign == point_signs[j]: # if point falls within line
            #                 list_remove.append(j)
            #         points = np.delete(points,list_remove,axis=0)

                    # lbound_type = "Interior"
                    # for j in connectivity:
                    #     if self.lines[j].lbound_type == "Boundary":
                    #         lbound_type = "Boundary"
                    #     break

                    # ind = 5
                    # norm_val = (3/n_spline_points)*(points[1].coord - points[0].coord)
                    # for k in range(ind,n_spline_points): # weighted average direction of previous two vectors
                    #     if np.abs(np.linalg.norm(curved_points[ind-1] - curved_points[ind-2])) < 1e-6: # on top of eachother
                    #         unit_vector = (0.5*(curved_points[1] + curved_points[0]))
                    #         point = self.newton_raphson(Jinvlambd_F_vect,init_vect=unit_vector)
                    #         curved_points = curved_points[0] + [point] + curved_points[1:-1] # last curved point is duplicate
                    #         ind = 5
                    #     else:
                    #         unit_vector = curved_points[ind-1] - (0.25*(curved_points[ind-2] + curved_points[ind-3] + curved_points[ind-4] + curved_points[ind-5]))
                    #         unit_vector = curved_points[ind-1] + ((unit_vector)/np.linalg.norm(unit_vector))*(rng.uniform(low=0,high=1, size=(2,)) * self.pinball_radius_vector_mag)
                    #         point = self.newton_raphson(Jinvlambd_F_vect,init_vect=unit_vector)
                    #         curved_points.append(self.newton_raphson(Jinvlambd_F_vect,init_vect=unit_vector)) # +(unit_vector*self.pinball_radius_vector_mag)))
                    #         ind += 1