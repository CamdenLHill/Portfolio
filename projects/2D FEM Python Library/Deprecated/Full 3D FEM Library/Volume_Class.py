# MEEN-672: Volume Class
# 10_23_2026
# Camden L. Hill

from pathlib import Path
import csv

from hashlib import sha256
import pickle
import base64
from time import perf_counter

import numpy as np
from scipy.interpolate import make_splprep
from sympy import diff,lambdify,simplify,Matrix,symbols # ,zeros,integrate,solve,Eq,sympify,S,solveset,expand,log,symbols # ,ones,

from Surface_Class import Surface
from Line_Class import Line
from Vertex_Class import Vertex

class Volume:
    def __init__(self,used_symbols,surface_equations,SCRIPT_DIR):# ,surface_directions):
        """
        Creating the control volume by creating and assigning a series of planes.
        """
        self.initial_time = perf_counter()
        self.start_time = self.initial_time
        self.n_s = len(surface_equations)
        self.used_symbols = used_symbols
        for i in used_symbols: # set symbols as part of class instead of global variable
            setattr(self,str(i),i)
        self.p_names = ["S{}".format(i) for i in range(1,self.n_s+1)]
        self.v_names_volume = []
        self.v_cont_names_volume = []
        self.v_disc_names_volume = []
        self.l_names_volume = []
        self.l_edge_names_volume = []
        self.l_cross_names_volume = []
        self.l_cont_names_volume = []
        self.surfaces = {}
        self.lines_volume = {}
        self.vertices_volume = {}
        for i,name in enumerate(self.p_names):
            self.surfaces[name] = Surface(name,used_symbols,surface_equations[i])
        self.working_directory = SCRIPT_DIR
        self.end_time = perf_counter()
        self.print_time()
        print(">    Initialized Volume Class\n")

    def generate_all_intercept_vertices(self,plane_vertex_intersections,save_state="yes"):
        self.start_time = perf_counter()
        #### Insert save state
        initial_time,start_time,end_time = (self.initial_time,self.start_time,self.end_time) # copies instead of assigning
        del self.initial_time,self.start_time,self.end_time  # have to delete times stamps because randomizes hash
        unique_state_hash = sha256(str(pickle.dumps(tuple(sorted(vars(self).items())))).encode("utf-8")) # sha256(str(pickle.dumps(self.__dict__)).encode("utf-8"))
        # print(tuple(sorted(vars(self).items())))
        file_path = self.working_directory / "Output_Files/SaveState_1_Vertices_{}.csv".format(unique_state_hash.hexdigest())
        if (file_path.is_file() != True) or (save_state != "yes"):
        ######################################################################
            self.v_names_volume = ["V{}".format(i) for i in range(1,len(plane_vertex_intersections)+1)]
            for i,connectivity in enumerate(plane_vertex_intersections): # for i in range(self.n_s): # each surface
                n_connectivity = len(connectivity)
                if n_connectivity < 2:
                    raise ValueError("Fewer than 2 planes provided for connectivity.")
                else: # n_connectivity > 2: # only three planes are required to specify vertex even if others are connected to it
                    # connectivity EX: ("S1","S5","S6",etc....)
                    surfaces = [self.surfaces[connectivity[0]],self.surfaces[connectivity[1]]]
                    if n_connectivity > 2:
                        line_type = "Discrete"
                        surfaces.append(self.surfaces[connectivity[2]])
                    else:
                        line_type = "Continuous"
                Jinvlambd_F_vect = self.jacobian_newt_prep(surfaces)
                approx_point = self.newton_raphson(Jinvlambd_F_vect)
                vertex = Vertex(self.v_names_volume[i],line_type,connectivity,approx_point.flatten()) # numpy array (was tuple)
                self.vertices_volume[self.v_names_volume[i]] = vertex
                for j in connectivity:  # each plane in the connectivity tuple
                    surface = self.surfaces[j]
                    for k in connectivity.copy().pop(connectivity.index(j)):
                        if k not in surface.s_connect:
                            surface.s_connect.append(k)
                    if line_type == "Continuous":
                        surface.v_cont_names_surface.append(self.v_names_volume[i]) # gives name of vertex to surface
                        self.v_cont_names_volume.append(self.v_names_volume[i]) # gives name of vertex to volume
                    else: # line_type == "Discrete":
                        surface.v_disc_names_surface.append(self.v_names_volume[i]) # gives name of vertex to surface
                        self.v_disc_names_volume.append(self.v_names_volume[i]) # gives name of vertex to volume
                    surface.vertices_surface[self.v_names_volume[i]] = vertex
            verts = []
            for i in self.v_names_volume:
                verts.append(self.vertices_volume[i].coord)
            self.volume_bounds(verts)
            self.write_state(file_path,initial_time,start_time,end_time)
        else:
            self.initial_time,self.start_time,self.end_time = (initial_time,start_time,end_time)
            self.read_state(file_path)
        ######################################################################
        self.end_time = perf_counter()
        self.print_time()
        print(">    Found Vertices on all Discrete & Continuous Lines\n")

    def generate_all_lines(self,pinball_scale_factor,spline_points,save_state="yes"):
        self.start_time = perf_counter()
        initial_time,start_time,end_time = (self.initial_time,self.start_time,self.end_time) # copies instead of assigning
        del self.initial_time,self.start_time,self.end_time  # have to delete times stamps because randomizes hash
        unique_state_hash = sha256(str(pickle.dumps(tuple(sorted(vars(self).items())))).encode("utf-8")) # sha256(str(pickle.dumps(self.__dict__)).encode("utf-8"))
        # print(tuple(sorted(vars(self).items())))
        file_path = self.working_directory / "Output_Files/SaveState_2_Lines_{}.csv".format(unique_state_hash.hexdigest())
        if (file_path.is_file() != True) or (save_state != "yes"):
        ######################################################################
            def calculate_continuous_line(self,lines,key,point_num1,n_spline_points=20):
                # Pseudo-inverse # should only require one Newton-Raphson iteration (It doesn't. Requires a lot more)
                surface1,surface2 = [self.surfaces[i] for i in point_num1.connect]
                Jinvlambd_F_vect = self.jacobian_newt_prep([surface1,surface2])
                curved_points = [point_num1.coord] # [np.array([point_num1.coord]).T]
                rng = np.random.default_rng(seed=42)
                unit_vector = curved_points[0] + (rng.uniform(low=-1,high=1, size=(3,)) * self.pinball_radius_vector_mag)
                curved_points.append(self.newton_raphson(Jinvlambd_F_vect,init_vect=unit_vector))
                unit_vector = curved_points[1]-curved_points[0]
                unit_vector = curved_points[1] + ((unit_vector)/np.linalg.norm(unit_vector))*(rng.uniform(low=0,high=1, size=(3,)) * self.pinball_radius_vector_mag) # curved_points[k-1] + (curved_points[k-1]-curved_points[k-2]) + (rng.uniform(low=-1,high=1, size=(3,)) * self.pinball_radius_vector_mag) # (curved_points[k-1]-curved_points[k-2])/np.linalg.norm(curved_points[k-1]-curved_points[k-2])
                curved_points.append(self.newton_raphson(Jinvlambd_F_vect,init_vect=unit_vector))# +(unit_vector*self.pinball_radius_vector_mag)))
                for k in range(3,5): # weighted average direction of previous two vectors
                    unit_vector = curved_points[k-1] - (0.5*(curved_points[k-2] + curved_points[k-3]))
                    unit_vector = curved_points[k-1] + ((unit_vector)/np.linalg.norm(unit_vector))*(rng.uniform(low=0,high=1, size=(3,)) * self.pinball_radius_vector_mag) # curved_points[k-1] + (curved_points[k-1]-curved_points[k-2]) + (rng.uniform(low=-1,high=1, size=(3,)) * self.pinball_radius_vector_mag) # (curved_points[k-1]-curved_points[k-2])/np.linalg.norm(curved_points[k-1]-curved_points[k-2])
                    curved_points.append(self.newton_raphson(Jinvlambd_F_vect,init_vect=unit_vector))# +(unit_vector*self.pinball_radius_vector_mag)))
                for k in range(5,n_spline_points): # weighted average direction of previous two vectors
                    unit_vector = curved_points[k-1] - (0.25*(curved_points[k-2] + curved_points[k-3] + curved_points[k-4] + curved_points[k-5]))
                    unit_vector = curved_points[k-1] + ((unit_vector)/np.linalg.norm(unit_vector))*(rng.uniform(low=0,high=1, size=(3,)) * self.pinball_radius_vector_mag) # curved_points[k-1] + (curved_points[k-1]-curved_points[k-2]) + (rng.uniform(low=-1,high=1, size=(3,)) * self.pinball_radius_vector_mag) # (curved_points[k-1]-curved_points[k-2])/np.linalg.norm(curved_points[k-1]-curved_points[k-2])
                    curved_points.append(self.newton_raphson(Jinvlambd_F_vect,init_vect=unit_vector))# +(unit_vector*self.pinball_radius_vector_mag)))
                ordered_points = order_points(curved_points,n_spline_points) # [i.T.flatten() for i in curved_points]
                lines[key] = ordered_points
                return lines
            def order_points(points,n_spline_points):
                points = np.unique(np.array(points),axis=0)
                order_points = [points[0]]
                sorted_vectors = np.delete(points,[0],axis=0) # points[sorted_indices,columns].T # np.take_along_axis(points, sorted_indices[:, np.newaxis], axis=0) # points[sorted_indices,:]
                for i in range(n_spline_points-1):
                    distances = np.linalg.norm(sorted_vectors - order_points[-1], axis=1)
                    sorted_indices = np.argsort(distances)
                    sorted_vectors = sorted_vectors[sorted_indices]
                    order_points.append(sorted_vectors[0])
                    sorted_vectors = np.delete(sorted_vectors,[0],axis=0)
                # continuous_lines_keys.append(point_num1.connect)
                return np.array(order_points)
            ######################################
            self.pinball_scale_factor = pinball_scale_factor
            self.line_interpolation_points = spline_points
            ######################################
            self.pinball_radius_vector = self.pinball_scale_factor*self.pinball_radius_vector
            self.pinball_radius_vector_mag = self.pinball_scale_factor*self.pinball_radius_vector_mag
            t = symbols("t",real=True)
            lines,plane_intersection_lines_keys,cross_plane_lines_keys,continuous_lines_keys,duplicate_list = [{},[],[],[],[]]
            for i in range(self.n_s): # for i in range(self.n_s): # each surface
                surface = self.surfaces[self.p_names[i]]
                vertices = surface.vertices_surface
                for j,vertex1 in enumerate(surface.v_disc_names_surface[:-1]): # combinatorial loop with no repeats (DOES NOT check first)
                    vertex1 = vertices[vertex1]
                    ######################## Generates STRAIGHT plane intersection lines and other possible lines in space
                    # print("Shared Connectivity:")
                    for k,vertex2 in enumerate(surface.v_disc_names_surface[j+1:]):
                        vertex2 = vertices[vertex2]
                        shared_connectivity = []
                        for l in range(len(vertex1.connect)):  # combinatorial loop with no repeats (DOES check first)
                            for q in range(len(vertex2.connect)):
                                # print("({},{})".format(l,q))
                                if vertex1.connect[l] == vertex2.connect[q]:
                                    shared_connectivity.append(vertex1.connect[l])
                                    break
                        shared_connectivity = tuple(shared_connectivity) # keys must be hashable        
                        # print(shared_connectivity)
                        key = (vertex2.id,shared_connectivity,vertex2.ltype) # should only ever have max shared connectivity of 2 for vertices
                        val1,val2 = [(vertex1.id,vertex2.id),(vertex2.id,vertex1.id)]
                        if (val1 not in duplicate_list) and (val2 not in duplicate_list):
                            line_equation = lambdify(t,Matrix([simplify(vertex2.coord[l] + (t*(vertex1.coord[l] - vertex2.coord[l]))) for l in range(3)]),modules="numpy")
                            lines[key] = (vertex1,vertex2,line_equation)
                            if len(shared_connectivity) < 2:
                                cross_plane_lines_keys.append(key)
                            else:
                                plane_intersection_lines_keys.append(key)
                            duplicate_list.append(val1)
                for j,vertex1 in enumerate(surface.v_cont_names_surface): # continuous lines (circle,ellips,etc...)
                    vertex1 = vertices[vertex1]
                    key = (vertex1.id,vertex1.connect,vertex1.ltype)
                    if (key not in duplicate_list):
                        continuous_lines_keys.append(key)
                        lines[key] = (vertex1)
                        duplicate_list.append(key)
            val1,val2 = [len(lines.keys()),(len(plane_intersection_lines_keys)+(len(cross_plane_lines_keys))+(len(continuous_lines_keys)))]
            if val1 != val2:
                raise IndexError("Duplication check isn't working. Could mean shared_connectivity contains more than 2 values. {} != {}".format(val1,val2))
            for i,keys in enumerate([plane_intersection_lines_keys,cross_plane_lines_keys,continuous_lines_keys]):
                for j in keys: # Pseudo-Inverse
                    spline_vals = [20]
                    for k in j[1]: # surfaces
                        for l in range(len(spline_points)):
                            if k == spline_points[l][0]:
                                # val = temp_spline_points.pop(l) # removes value from temporary list for less iterations
                                spline_vals.append(spline_points[l][1])
                                break
                    spline_vals = np.max(spline_vals)
                    surfaces_temp = [self.surfaces[j[1][0]]]
                    if j[2] == "Discrete":
                    ############### Discrete Lines with 1 plane (mapping plane EX: ("S1")) (straight line initial guess)
                        if len(j[1]) == 2:
                            ############### Discrete Lines with 2 planes (mapping plane EX: ("S1","S3")) (straight line initial guess)
                            surfaces_temp.append(self.surfaces[j[1][1]])
                        Jinvlambd_F_vect = self.jacobian_newt_prep(surfaces_temp)
                        points = [lines[j][0].coord] # appends first point
                        tvals = np.linspace(0,1,spline_vals)
                        for l in tvals[1:-1]:# range(1,self.line_interpolation_points-1):
                            points.append(self.newton_raphson(Jinvlambd_F_vect,init_vect=lines[j][2](l)).flatten())
                        points.append(lines[j][1].coord) # appends last point
                        ordered_points = order_points(points,spline_vals)
                        lines[j] = ordered_points
                    else: ############### Continuous Lines (mapping plane EX: ("S1","S5")) (pinball initial guess then successive direction vector prediction)
                        lines = calculate_continuous_line(self,lines,j,self.vertices_volume[j[0]],n_spline_points=spline_vals) # already just shared connectivity
                        lines[j] = np.vstack([lines[j], lines[j][0]])
            ############# Make lines objects
            line_names = ["L{}".format(i) for i in range(1,1+len(list(lines.keys())))]
            ind1 = 0
            for key in plane_intersection_lines_keys: # line_id,line_type,used_symbols,connectivity,spline_obj
                spline, u = make_splprep(x=lines[key].T, s=1e-2) # s: error, upper bound: nest=int(0.5*len(lines[key]))
                line = Line(line_names[ind1],"Edge Discrete",key[0],spline,u[0],u[-1])#,lines[key]) # spline object
                for surface_id in key[1]: # shared_connectivity
                    surface = self.surfaces[surface_id]
                    surface.lines_surface[line_names[ind1]] = line
                    surface.l_edge_names_surface.append(line_names[ind1])
                    self.lines_volume[line_names[ind1]] = line
                    self.l_edge_names_volume.append(line_names[ind1])
                    self.l_names_volume.append(line_names[ind1])
                ind1 += 1
            for key in cross_plane_lines_keys:
                spline, u = make_splprep(x=lines[key].T, s=1e-2) # s: error, upper bound: nest=int(0.5*len(lines[key]))
                line = Line(line_names[ind1],"Cross Discrete",key[0],spline,u[0],u[-1])#,lines[key]) # spline object
                for surface_id in key[1]: # shared_connectivity
                    surface = self.surfaces[surface_id]
                    surface.lines_surface[line_names[ind1]] = line
                    surface.l_cross_names_surface.append(line_names[ind1])
                    self.lines_volume[line_names[ind1]] = line
                    self.l_cross_names_volume.append(line_names[ind1])
                    self.l_names_volume.append(line_names[ind1])
                ind1 += 1
            for key in continuous_lines_keys:
                #### Have to make spline periodic for continuous shapes
                spline, u = make_splprep(x=lines[key].T, bc_type="periodic",s=1e-2) # s: error, upper bound: nest=int(0.5*len(lines[key])), bc_type="periodic"
                line = Line(line_names[ind1],"Continuous",key[0],spline,u[0],u[-1])#,lines[key]) # spline object
                for surface_id in key[1]: # shared_connectivity
                    surface = self.surfaces[surface_id]
                    surface.lines_surface[line_names[ind1]] = line
                    surface.l_cont_names_surface.append(line_names[ind1])
                    self.lines_volume[line_names[ind1]] = line
                    self.l_cont_names_volume.append(line_names[ind1])
                    self.l_names_volume.append(line_names[ind1])
                ind1 += 1
            self.write_state(file_path,initial_time,start_time,end_time)
        else:
            self.initial_time,self.start_time,self.end_time = (initial_time,start_time,end_time)
            self.read_state(file_path)
        ######################################################################
        self.end_time = perf_counter()
        self.print_time()
        print(">    Created & Assigned all Line Objects\n")

    def create_volume_mesh(self,linear_density,plane_normal_directions,density_type=None,randomness=0.005,save_state="yes"):
        self.start_time = perf_counter()
        #### Insert save state
        initial_time,start_time,end_time = (self.initial_time,self.start_time,self.end_time) # copies instead of assigning
        del self.initial_time,self.start_time,self.end_time  # have to delete times stamps because randomizes hash
        unique_state_hash = sha256(str(pickle.dumps(tuple(sorted(vars(self).items())))).encode("utf-8")) # sha256(str(pickle.dumps(self.__dict__)).encode("utf-8"))
        # print(tuple(sorted(vars(self).items())))
        file_path = self.working_directory / "Output_Files/SaveState_3_FirstMesh_{}.csv".format(unique_state_hash.hexdigest())
        if (file_path.is_file() != True) or (save_state != "yes"):
            # if plane_normal_directions == None:
            #     plane_normal_directions = [1 for i in range(self.p_names)]
            if density_type == None:
                density_type = [1,1,1]
            density_type = np.array(density_type)
            density_type = density_type/np.linalg.norm(density_type)
            line_points = np.array([[]])
            for i,lname in enumerate(self.l_names_volume): #### sets new volume bounds with line information
                line = self.lines_volume[lname]
                n_uvals = 101
                uvals = np.linspace(line.u_start,line.u_end,n_uvals)
                line_points = np.vstack([line_points,line.spline(uvals)]) # spline_vals
            self.volume_bounds(line_points) # not assigning to value bc don't need points
            n_directions = np.round(linear_density*(density_type / np.min(density_type))) # n_points * density_normalized
            xvals,yvals,zvals = [np.linspace(self.x_min,self.x_max,n_directions[0]),np.linspace(self.y_min,self.y_max,n_directions[1]),np.linspace(self.z_min,self.z_max,n_directions[2])]
            points = []
            rng = np.random.default_rng(seed=42)
            low_pinball,high_pinball = [-self.pinball_radius_vector_mag*(randomness),self.pinball_radius_vector_mag*(randomness)]
            new_eqs = []
            for i in plane_normal_directions:
                if i[1] == 1:
                    new_eqs.append(i[])
            for i in range(n_directions[0]):
                for j in range(n_directions[1]):
                    for k in range(n_directions[2]):
                        points.append(np.array([xvals[i],yvals[j],zvals[k]]) + rng.uniform(low=low_pinball,high=high_pinball, size=(3,)))
            # even_nums = [2*i for i in range(1,11)]# values squared to the twentieth power
            ######
            self.write_state(file_path,initial_time,start_time,end_time)
        else:
            self.initial_time,self.start_time,self.end_time = (initial_time,start_time,end_time)
            self.read_state(file_path)
        ######################################################################
        self.end_time = perf_counter()
        self.print_time()
        print(">    Found Vertices on all Discrete & Continuous Lines\n")

    def jacobian_newt_prep(self,surfaces):
        n_surfaces = len(surfaces)
        # if n_surfaces < 2:
        #     raise ValueError("Fewer than 2 planes provided for connectivity.")
        J = Matrix([[surfaces[i].gradx,surfaces[i].grady,surfaces[i].gradz] for i in range(n_surfaces)])
        F_vect = Matrix([[surfaces[i].s_eq] for i in range(n_surfaces)])
        if n_surfaces == 3:
            Jinv = J.inv()
        else: # Pseudo-inverse # should only require one Newton-Raphson iteration (It doesn't. Requires a lot more)
            JT = J.T
            Jinv = JT*((J*JT).inv())
        return lambdify((self.x,self.y,self.z),Jinv*F_vect,modules="numpy")

    def newt_alg(self,Jinvlambd_F_vect,vect,total_iter,error,max_iter,convergence_function): # Newton-Raphson Algorithm in itself
        for i in range(max_iter):
            new_vect = vect - (Jinvlambd_F_vect(vect[0,0],vect[1,0],vect[2,0]) * convergence_function(i)) #*rate_constant)
            error_val = np.sum(np.abs(new_vect - vect)) # abs(new_vect[0] - vect[0]) + abs(new_vect[1] - vect[1]) + abs(new_vect[2] - vect[2])
            total_iter += 1
            if error_val < error:
                # print("Final Iter {}, vect\n{}, error = {}".format(total_iter,new_vect,error_val))
                break 
            vect = new_vect
            # print("Iter {}, vect\n{}, error = {}".format(total_iter,new_vect,error_val))
        return vect, error_val, total_iter

    def newton_raphson(self,Jinvlambd_F_vect,init_vect=None,error=1e-12,max_iter=30,rate_constant=None):# rate_constant=None # 3D Newton-Raphson
        # Newton-Raphson container function that allows for variable rate_constants before calling algorithm itself
        if isinstance(init_vect,np.ndarray):
            init_vect = init_vect.reshape(3,1)
        else:
            init_vect = np.array([[1],[1],[1]])
        if rate_constant == None:
            val1 = 0.5
            rate_constant = (1/max_iter)*(np.log(val1/2))
            converge_fun = lambda x: (2*np.exp(rate_constant*x))
        else:
            val1 = rate_constant
            converge_fun = lambda x: rate_constant
        iterations = 0
        for i in range(5): # try again if result is nan
            result_vect, result_err, result_iterations = self.newt_alg(Jinvlambd_F_vect,init_vect,iterations,error,max_iter,converge_fun)
            if not np.isnan(result_err):
                break
            else:
                # shuffle initialization vector
                if np.sum(np.isnan(Jinvlambd_F_vect(init_vect[0,0],init_vect[1,0],init_vect[2,0]))) > 0:
                    rng = np.random.default_rng(seed=42)
                    rng.uniform(low=-1,high=1, size=(3,1))
                    init_vect = init_vect + rng.uniform(low=-1,high=1, size=(3,1))
                    for j in range(5):
                        if np.sum(np.isnan(Jinvlambd_F_vect(init_vect[0,0],init_vect[1,0],init_vect[2,0]))) > 0:
                            init_vect = init_vect + rng.uniform(low=-1,high=1, size=(3,1))
                        else:
                            break
                val1 *= 0.5
                rate_constant = (1/max_iter)*(np.log(val1/(4*val1)))
                converge_fun = lambda x: ((4*val1)*np.exp(rate_constant*x))
                iterations = result_iterations
        if result_err > error: # set convergence parameter at ultra low value
            # print(result_vect,result_err)
            rate_constant = (1/(max_iter*20))*(np.log(1e-10/val1))
            converge_fun = lambda x: (val1*np.exp(rate_constant*x))
            result_vect, result_err, iterations = self.newt_alg(Jinvlambd_F_vect,result_vect,iterations,error,max_iter*6,converge_fun)
            # print(result_vect,result_err)
            if result_err > 1e-6: # Decent indication of convergence if less than 1e-6
                raise ValueError("Didn't Converge")
        return result_vect.flatten() #, error, i+1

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
        xvals,yvals,zvals = [points[0,:],points[1,:],points[2,:]]
        self.xvals_vert = xvals
        self.yvals_vert = yvals
        self.zvals_vert = zvals
        self.x_min,self.x_max,self.y_min,self.y_max,self.z_min,self.z_max = [np.min(xvals),np.max(xvals),np.min(yvals),np.max(yvals),np.min(zvals),np.max(zvals)]
        self.pinball_radius_vector = np.array([-self.x_min+self.x_max,-self.y_min+self.y_max,-self.z_min+self.z_max])
        self.pinball_radius_vector_mag = np.linalg.norm(self.pinball_radius_vector)
        return points
        
    def print_time(self):
        print("Process Time: {:.4f} sec, Total Time: {:.4f} sec".format(self.end_time-self.start_time,self.end_time-self.initial_time))



############################ DEPRECATED

                # for j in range(n_uvals):
                #     xval,yval,zval = [spline_vals[j,0],spline_vals[j,1],spline_vals[j,2]]
                #     if xval < self.x_min: # sets new x bounds
                #         self.x_min = xval
                #     elif xval > self.x_max:
                #         self.x_max = xval
                #     if yval < self.y_min: # sets new y bounds
                #         self.y_min = yval
                #     elif yval > self.y_max:
                #         self.y_max = yval
                #     if zval < self.z_min: # sets new z bounds
                #         self.z_min = zval
                #     elif zval > self.z_max:
                #         self.z_max = zval

    # def save_vertices(self):
    #     with open('data.csv', mode='r', newline='', encoding='utf-8') as file:
    #         reader = csv.reader(file)
    #         for row in reader:
    #             print(row)  # Each row is a list of strings

            # temp_spline_points = list(tuple(spline_points)) # copies lists instead of same memory reference
            # for i,keys in enumerate([plane_intersection_lines_keys,cross_plane_lines_keys,continuous_lines_keys]):
            #     for j in keys: # Pseudo-Inverse
            #         spline_vals = [20]
            #         for k in j[1]: # surfaces
            #             for l in range(len(temp_spline_points)):
            #                 if k == temp_spline_points[l][0]:
            #                     val = temp_spline_points.pop(l) # removes value from temporary list for less iterations
            #                     spline_vals.append(val[1])
            #                     break

                # rng = np.random.default_rng(seed=42)
                # unit_vector = curved_points[0] + (rng.uniform(low=-1,high=1, size=(3,)) * self.pinball_radius_vector_mag)
                # curved_points.append(self.newton_raphson(Jinvlambd_F_vect,init_vect=unit_vector))
                # ####### Using a 
                # unit_vector = curved_points[1]-curved_points[0]
                # unit_vector = curved_points[1] + ((unit_vector)/np.linalg.norm(unit_vector))*(rng.uniform(low=0,high=1, size=(3,)) * self.pinball_radius_vector_mag) # curved_points[k-1] + (curved_points[k-1]-curved_points[k-2]) + (rng.uniform(low=-1,high=1, size=(3,)) * self.pinball_radius_vector_mag) # (curved_points[k-1]-curved_points[k-2])/np.linalg.norm(curved_points[k-1]-curved_points[k-2])
                # curved_points.append(self.newton_raphson(Jinvlambd_F_vect,init_vect=unit_vector))# +(unit_vector*self.pinball_radius_vector_mag)))
                # for k in range(3,8): # weighted average direction of previous two vectors
                #     unit_vector = curved_points[k-1] - (0.5*(curved_points[k-2] + curved_points[k-3]))
                #     unit_vector = curved_points[k-1] + ((unit_vector)/np.linalg.norm(unit_vector))*(rng.uniform(low=0,high=1, size=(3,)) * self.pinball_radius_vector_mag) # curved_points[k-1] + (curved_points[k-1]-curved_points[k-2]) + (rng.uniform(low=-1,high=1, size=(3,)) * self.pinball_radius_vector_mag) # (curved_points[k-1]-curved_points[k-2])/np.linalg.norm(curved_points[k-1]-curved_points[k-2])
                #     curved_points.append(self.newton_raphson(Jinvlambd_F_vect,init_vect=unit_vector))# +(unit_vector*self.pinball_radius_vector_mag)))
                # ####### Using a centroid-based method
                # temp_points = np.array(curved_points) # 4x3
                # centroid = np.mean(temp_points,axis=0)
                # for k in range(len(temp_points),n_spline_points):
                #     unit_vector = centroid + ((centroid - temp_points[-1,:])*rng.choice([-1,1],size=(3,)) * 10) # arbitrary scaling factor
                #     new_point = self.newton_raphson(Jinvlambd_F_vect,init_vect=unit_vector)
                #     curved_points.append(new_point)
                #     temp_points = np.delete(np.vstack((temp_points,new_point)),0,axis=0)
                #     centroid = np.mean(temp_points,axis=0)

        # # if n_surfaces < 2:
        # #     raise ValueError("Fewer than 2 planes provided for connectivity.")
        # J = Matrix([[surfaces[0].gradx,surfaces[0].grady,surfaces[0].gradz]])
        # F_vect = Matrix([[surfaces[0].s_eq]])
        # if n_surfaces < 3:
        #     # Pseudo-inverse # should only require one Newton-Raphson iteration (It doesn't. Requires a lot more)
        #     if n_surfaces > 1:
        #         J = J.col_join(Matrix([[surfaces[1].gradx,surfaces[1].grady,surfaces[1].gradz]]))
        #         F_vect = F_vect.col_join(Matrix([[surfaces[1].s_eq]]))
        #     JT = J.T #3x2
        #     Jinv = JT*((J*JT).inv()) # 3x2
        # else: # normal rank square jacobian
        #     J = J.col_join(Matrix([[surfaces[1].gradx,surfaces[1].grady,surfaces[1].gradz],
        #                        [surfaces[2].gradx,surfaces[2].grady,surfaces[2].gradz]]))
        #     F_vect = F_vect.col_join(Matrix([[surfaces[1].s_eq],[surfaces[2].s_eq]]))
        #     Jinv = J.inv()
        # # Jinvlambd = lambdify((self.x,self.y,self.z),Jinv,modules="numpy")
        # # F_vect = lambdify((self.x,self.y,self.z),simplify(F_vect),modules="numpy") # must be 2x1 to make 3x1
        # return lambdify((self.x,self.y,self.z),Jinv*F_vect,modules="numpy")

                ##### reversing interpolation direction
                # curved_points.reverse()
                # for k in range(n_spline_points-2,(2*n_spline_points)-2):
                #     rng = np.random.default_rng(seed=k)
                #     unit_vector = curved_points[k-1] +(rng.uniform(low=-1,high=1, size=(3,)) * self.pinball_radius_vector_mag) # (curved_points[k-1]-curved_points[k-2])/np.linalg.norm(curved_points[k-1]-curved_points[k-2])
                #     curved_points.append(self.newton_raphson(Jinvlambd_F_vect,init_vect=unit_vector))# +(unit_vector*self.pinball_radius_vector_mag)))

                # for i in self.p_names:
                #     plane = self.surfaces[i]
                #     plane.remove_duplicate_vertices() # removes from duplicates only from single surface not global
                #     # plane.n_v_surface = len(plane.v_names_surface)
                #     plane_binary = pickle.dumps(plane)
                #     file.write("{},{}\n".format(i,base64.b64encode(plane_binary).decode('utf-8')))
                #     # for j in range(len(plane.vertices_surface)):
                #     #     verts.append(plane.vertices_surface[j])
                #         # file.write("{},{},{}\n".format(i,plane.vertices_surface[j].connect,plane.vertices_surface[j].coord))

                # for row in reader:
                #     self.surfaces[row[0]] = pickle.loads(base64.b64decode(row[1].encode('utf-8')))
                #     for i,name in enumerate(self.surfaces[row[0]].v_disc_names_surface):
                #         if name not in self.v_names_volume:
                #             vertex = self.surfaces[row[0]].vertices_surface[name]
                #             self.v_disc_names_volume.append(name) # gives name of vertex to volume
                #             self.v_names_volume.append(name)
                #             self.vertices_volume[name] = vertex # ASSIGNS vertex to volume dict
                #     for i,name in enumerate(self.surfaces[row[0]].v_cont_names_surface):
                #         if name not in self.v_names_volume:
                #             vertex = self.surfaces[row[0]].vertices_surface[name]
                #             self.v_cont_names_volume.append(name) # gives name of vertex to volume
                #             self.v_names_volume.append(name)
                #             self.vertices_volume[name] = vertex # ASSIGNS vertex to volume dict

# unique_state_hash = sha256("{}{}".format([pickle.dumps(self.surfaces[i]) for i in self.p_names],(plane_vertex_intersections)).encode("utf-8"))

        # for i in range(self.n_s): # for i in range(self.n_s): # each surface
        #     surface = self.surfaces[self.p_names[i]]
        #     vertices = surface.vertices_surface
        #     for j,vertex1 in enumerate(surface.v_names_surface[:-1]): # combinatorial loop with no repeats (DOES NOT check first)
        #         vertex1 = vertices[vertex1]
        #         if vertex1.ltype == "Discrete": # skipping continuous lines (circle,ellips,etc...)
        #             ######################## Generates STRAIGHT plane intersection lines and other possible lines in space
        #             # print("Shared Connectivity:")
        #             for k,vertex2 in enumerate(surface.v_names_surface[j+1:]):
        #                 vertex2 = vertices[vertex2]
        #                 shared_connectivity = []
        #                 for l in range(len(vertex1.connect)):  # combinatorial loop with no repeats (DOES check first)
        #                     for q in range(len(vertex2.connect)):
        #                         # print("({},{})".format(l,q))
        #                         if vertex1.connect[l] == vertex2.connect[q]:
        #                             shared_connectivity.append(vertex1.connect[l])
        #                             break
        #                 shared_connectivity = tuple(shared_connectivity) # keys must be hashable        
        #                 # print(shared_connectivity)
        #                 key = (vertex2.id,shared_connectivity,vertex2.ltype) # should only ever have max shared connectivity of 2 for vertices
        #                 if vertex2.ltype == "Discrete": # straight line approximation
        #                     # if (vertex2.id not in cross_plane_lines_keys) or (vertex2.id not in plane_intersection_lines_keys):
        #                     val1,val2 = [(vertex1.id,vertex2.id),(vertex2.id,vertex1.id)]
        #                     if (val1 not in duplicate_list) and (val2 not in duplicate_list):
        #                         line_equation = lambdify(t,Matrix([simplify(vertex2.coord[l] + (t*(vertex1.coord[l] - vertex2.coord[l]))) for l in range(3)]),modules="numpy")
        #                         lines[key] = (vertex1,vertex2,line_equation)
        #                         if len(shared_connectivity) < 2:
        #                             cross_plane_lines_keys.append(key)
        #                         else:
        #                             plane_intersection_lines_keys.append(key)
        #                         duplicate_list.append(val1)
        #                 else: # continuous lines (circle,ellips,etc...)
        #                     key = (vertex2.id,vertex2.connect,vertex2.ltype)
        #                     if (key not in duplicate_list):
        #                         continuous_lines_keys.append(key)
        #                         lines[key] = (vertex2)
        #                         duplicate_list.append(key)
        #             ########################
        #         else: # continuous lines (circle,ellips,etc...)
        #             key = (vertex1.id,vertex1.connect,vertex1.ltype)
        #             if (key not in duplicate_list):
        #                 continuous_lines_keys.append(key)
        #                 lines[key] = (vertex1)
        #                 duplicate_list.append(key)

        # ############### Discrete Lines with 2 planes (mapping plane EX: ("S1","S3")) (straight line initial guess)
        # for i in plane_intersection_lines_keys: # Pseudo-Inverse
        #     print(i[0])
        #     if isinstance(i[0],tuple) == True:
        #         raise TypeError("Tuple instead of list. Improper assignment further up in code.")
        #     surfaces = [getattr(self,i[0][0]),getattr(self,i[0][1])]
        #     Jinvlambd_F_vect = self.jacobian_newt_prep(surfaces)
        #     s_id1,s_id2 = [i[0][0],i[0][1]]
        #     spline_vals = [20]
        #     for j in [s_id1,s_id2]:
        #         for k in range(len(spline_points)):
        #             if j == spline_points[k][0]:
        #                 spline_vals.append(spline_points[k][1])
        #                 break
        #     spline_vals = np.max(spline_vals)
        #     points = [np.array(i[2])] # appends first point
        #     tvals = np.linspace(0,1,spline_vals)
        #     for l in tvals[1:-1]:# range(1,self.line_interpolation_points-1):
        #         points.append(self.newton_raphson(Jinvlambd_F_vect,init_vect=lines[i](l),rate_constant=1e-4).flatten())
        #     points.append(np.array(i[1])) # appends last point
        #     ordered_points = order_points(points,spline_vals)
        #     lines[i] = ordered_points
        #     lines[(i[0],spline_vals)] = lines.pop(i) # renames to just shared connectivity tuple & spline points

        # ############### Discrete Lines with 1 plane (mapping plane EX: ("S1")) (straight line initial guess)
        # for i in cross_plane_lines_keys: # Pseudo-Inverse
        #     print(i[0])
        #     if isinstance(i[0],tuple) == True:
        #         raise TypeError("Tuple instead of list. Improper assignment further up in code.")
        #     surfaces = [getattr(self,i[0][0])]
        #     s_id1 = i[0][0]
        #     Jinvlambd_F_vect = self.jacobian_newt_prep(surfaces)
        #     spline_vals = [20]
        #     for k in range(len(spline_points)):
        #         if s_id1 == spline_points[k][0]:
        #             spline_vals.append(spline_points[k][1])
        #             break
        #     spline_vals = np.max(spline_vals)
        #     points = [np.array(i[2])] # appends first point
        #     tvals = np.linspace(0,1,spline_vals)
        #     for l in tvals[1:-1]:# range(1,self.line_interpolation_points-1):
        #         points.append(self.newton_raphson(Jinvlambd_F_vect,init_vect=lines[i](l),rate_constant=1e-4).flatten())
        #     points.append(np.array(i[1])) # appends last point
        #     ordered_points = order_points(points,spline_vals)
        #     lines[i] = ordered_points
        #     lines[(i[0],spline_vals)] = lines.pop(i) # renames to just shared connectivity tuple & spline points

        # ############### Continuous Lines (mapping plane EX: ("S1","S5")) (pinball initial guess then successive direction vector prediction)
        # for i in continuous_lines_keys: # Pseudo-Inverse
        #     print(i[0])
        #     if isinstance(i[0],tuple) == True:
        #         raise TypeError("Tuple instead of list. Improper assignment further up in code.")
        #     s_id1,s_id2 = [i[0][0],i[0][1]]
        #     spline_vals = [20]
        #     for j in [s_id1,s_id2]:
        #         for k in range(len(spline_points)):
        #             if j == spline_points[k][0]:
        #                 spline_vals.append(spline_points[k][1])
        #                 break
        #     spline_vals = np.max(spline_vals)
        #     lines,continuous_lines_keys = calculate_continuous_line(self,lines,key,lines[i],np.max(spline_vals)) # already just shared connectivity
        #     lines[(i,spline_vals)] = lines.pop(i) # renames to just shared connectivity tuple & spline points

        # if n_surfaces > 2: # only three planes are required to specify vertex even if others are connected to it
        #     # connectivity EX: ("S1","S5","S6",etc....)
        #     J = Matrix([[surfaces[0].gradx,surfaces[0].grady,surfaces[0].gradz],
        #                 [surfaces[1].gradx,surfaces[1].grady,surfaces[1].gradz],
        #                 [surfaces[2].gradx,surfaces[2].grady,surfaces[2].gradz]])
        #     Jinv = simplify(J.inv())
        #     Jinvlambd = lambdify((self.x,self.y,self.z),Jinv,modules="numpy")
        #     F_vect = lambdify((self.x,self.y,self.z),simplify(Matrix([[surfaces[0].s_eq],[surfaces[1].s_eq],[surfaces[2].s_eq]])),modules="numpy")
        # elif n_surfaces > 1: # n_surfaces > 1:
        #     # Pseudo-inverse # should only require one Newton-Raphson iteration (It doesn't. Requires a lot more)
        #     J = Matrix([[surfaces[0].gradx,surfaces[0].grady,surfaces[0].gradz],
        #                 [surfaces[1].gradx,surfaces[1].grady,surfaces[1].gradz]]) # 2x3
        #     JT = J.T #3x2
        #     Jinv = simplify(JT*((J*JT).inv())) # 3x2
        #     Jinvlambd = lambdify((self.x,self.y,self.z),Jinv,modules="numpy")
        #     F_vect = lambdify((self.x,self.y,self.z),simplify(Matrix([[surfaces[0].s_eq],[surfaces[1].s_eq]])),modules="numpy") # must be 2x1 to make 3x1
        # else:
        #     # Pseudo-inverse # should only require one Newton-Raphson iteration (It doesn't. Requires a lot more)
        #     J = Matrix([[surfaces[0].gradx,surfaces[0].grady,surfaces[0].gradz]]) # 2x3
        #     JT = J.T #3x2
        #     Jinv = simplify(JT*((J*JT).inv())) # 3x2
        #     Jinvlambd = lambdify((self.x,self.y,self.z),Jinv,modules="numpy")
        #     F_vect = lambdify((self.x,self.y,self.z),simplify(Matrix([[surfaces[0].s_eq]])),modules="numpy") # must be 2x1 to make 3x1