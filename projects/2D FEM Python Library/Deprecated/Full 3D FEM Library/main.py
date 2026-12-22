# MEEN-672: Final Project
# 10_20_2026
# Camden L. Hill

from sympy import symbols

from Volume_Class import Volume
from VisualizeGeometry_Class import VisualizeGeometry

from pathlib import Path
# from time import perf_counter

SCRIPT_DIR = Path(__file__).resolve().parent

x,y,z,s,t,theta = symbols("x y z s t theta",real=True)

pinball_scale_factor = 0.1 # describes the pinball radius relative to full geometry's bounding box. (Not full proof but reasonable)
spline_points = [("S7",100)] # points to make up parametric spline (Default: 20)

plane_equations = [x, # x-plane/yz-plane
                   y, # y-plane/xz-plane
                   z, # z-plane/xy-plane
                   x-11, # x-plane/yz-plane offset +11
                   (y**1.1)+(0.1*(x**1))+(0.1*(z**1))-10, # y-plane/xz-plane offset +10 # (y**1.1)+(0.1*(x**1.1))+(0.1*(z**1.1))-10
                   z -9, # z-plane/xy-plane +9
                   (((x-5)**2)/9) + (((z-5)**2)/16) - 1 # elliptical hole plane
                   ]

plane_vertex_intersections = [("S1","S2","S3"),("S1","S2","S6"),("S1","S5","S3"),("S1","S5","S6"), # All x-plane vertices
                              ("S4","S2","S3"),("S4","S2","S6"),("S4","S5","S3"),("S4","S5","S6"), # All other unique points on X2
                              ("S2","S7"),("S5","S7")] # Continuous Shapes/ plane that only intersects one other

linear_density = 16 # approximate number of points in each direction
density_type = [1,1.5,1] # (0,+inf] specifies directional point density
randomness = 0.005

plane_normal_directions = [("S1",1),("S2",1),("S3",1),("S4",-1),("S5",-1),("S6",-1),("S7",1)]

test_volume = Volume([x,y,z],plane_equations,SCRIPT_DIR) # Classes could be configured to handle r,theta, or phi as well # should axis dimensions
test_volume.generate_all_intercept_vertices(plane_vertex_intersections,save_state="yes") # ,save_state="yes" #### Save state is turned off only for testing.
test_volume.generate_all_lines(pinball_scale_factor,spline_points,save_state="yes") # ,save_state="yes" #### Save state is turned off only for testing.
test_volume.create_volume_mesh(linear_density,plane_normal_directions,density_type,randomness,save_state="no")
test_volume_visualize = VisualizeGeometry(test_volume)
test_volume_visualize.plot_3D(vertices="yes",
                              lines="yes",
                              surfaces=None,
                              volume=None,
                              # n_lines=None,
                              ltypes=["Continuous","Edge Discrete"],
                              lcoords=None, # Must = None bc Volume class currently doesn't retain points since spline working correctly
                              scoords=None)
print()

#### PLAN
# 1.   Get points on fully-continuous lines
# 2.   Create Vector Equations for lines and planes
# 2.1  Linear Interpolation and Parametrization of lines
# 2.2  Save Line Equations in seperate CSV as string with hash
# 3.   Get line length from vector equations
# 4.   Plot Lines
# 4.1  Plot Planes
# TODO
# 4.2  Create New Mesh Class and clear memory of existing classes and variables
# 5.   Mesh lines according to density or fixed number of points
# 6.   Mesh planes according to density or fixed number of points
# 7.   Mesh volume according to density or fixed number of points
# 8.   Specify quadratic on lines, planes, or volume
# 9.   Create Linear Elements
# 10.  Convert Linear Elements to Quadratic
# 10.1 Create Standardized shape functions depending on element shapes
# 11.  Check Jacobians and reconfigure inverted nodes
# 12.  

#### What I would do if I had to start over:

# Use 3D Bisection Method instead of Newton-Raphson
# Write parametrization for planes that can be inverted in addition to other numerical methods
# Architect the classes differently

############################################################################################################################ DEPRECATED CODE

   # def determine_each_surfaces_lines(self,plane_connectivity):
    #     for i in range(self.n_s):
    #         primary_surface = getattr(self,self.plane_ids[i])
    #         setattr(primary_surface,"l_parametric",(0,0,0))
    #         connectivity = plane_connectivity[i]
    #         for j in range(len(connectivity)):
    #             secondary_surface = connectivity[j][0]
    #             ##### Now parametrize the line
    #             # finding shared variable for substitution.
    #             var_inds = [x,y,z]
    #             prim_hasvar = [primary_surface.has(x),primary_surface.has(y),primary_surface.has(z)]
    #             sec_hasvar = [secondary_surface.has(x),secondary_surface.has(y),secondary_surface.has(z)]
    #             prim_invvar = [len(solve(primary_surface,x))>0,len(solve(primary_surface,y))>0,len(solve(primary_surface,z))>0] # Each equality provides FALSE if plane not a function of variable
    #             sec_invvar = [len(solve(secondary_surface,x))>0,len(solve(secondary_surface,y))>0,len(solve(secondary_surface,z))>0] # Each equality provides FALSE if plane not a function of variable
    #             prim_suminv = sum([prim_invvar[k]*1 for k in range(3)])
    #             sec_suminv = sum([sec_invvar[k]*1 for k in range(3)])
    #             shared_vars = [prim_hasvar[k] == sec_hasvar[k] for k in range(3)]
    #             if prim_suminv == 0:
    #                 raise ValueError("Primary Equation is entirely non-invertible.\nPrimary:{}\nSecondary;{}".format(primary_surface,secondary_surface))
    #             elif prim_suminv == 1:
    #                 print("Primary Equation has 2 non-invertible cartesian directions.\nPrimary:{}\nSecondary;{}".format(primary_surface,secondary_surface))
    #                 # raise ValueError("Primary Equation has 2 non-invertible cartesian directions.\nPrimary:{}\nSecondary;{}".format(primary_surface,secondary_surface))
    #             if sec_suminv == 0:
    #                 raise ValueError("Secondary Equation is entirely non-invertible.\nPrimary:{}\nSecondary;{}".format(primary_surface,secondary_surface))
    #             elif sec_suminv == 1:
    #                 print("Secondary Equation has 2 non-invertible cartesian directions.\nPrimary:{}\nSecondary;{}".format(primary_surface,secondary_surface))
    #                 # raise ValueError("Secondary Equation has 2 non-invertible cartesian directions.\nPrimary:{}\nSecondary;{}".format(primary_surface,secondary_surface))

    #             n_shared_vars = len(shared_vars)
    #             if n_shared_vars == 1:
    #                 # if (prim_invvar[i] == False) or (sec_invvar[i] == False):
    #                 ###### Gives the shared variable
    #                 for k in range(n_shared_vars):
    #                     if shared_vars[k] == True:
    #                         if k == 0:
    #                             prim_ind = 0
    #                             sec_inds = [1,2]
    #                         elif k == 1:
    #                             prim_ind = 1
    #                             sec_inds = [0,2]
    #                         elif k == 2:
    #                             prim_ind = 2
    #                             sec_inds = [0,1]
    #                 ###### Checks if configuration is a solvable one
    #                 if (prim_invvar[prim_ind] == False) or (sec_hasvar[prim_ind] == False): # one of shared is NOT invertible -> Must be made =t.
    #                     if prim_hasvar[sec_inds[0]] == True:
    #                         if prim_invvar[sec_inds[0]] == False: #### Already know if more than two equations are non invertible
    #                             raise ValueError("Primary Equation's Secondary Variable is non-invertible\nPrimary:{}\nSecondary;{}".format(primary_surface,secondary_surface))
    #                     else: # prim_hasvar[sec_inds[1]] == True:
    #                         if prim_invvar[sec_inds[1]] == False: #### Already know if more than two equations are non invertible
    #                             raise ValueError("Primary Equation's Secondary Variable is non-invertible\nPrimary:{}\nSecondary;{}".format(primary_surface,secondary_surface))
    #                     if sec_hasvar[sec_inds[0]] == True:
    #                         if sec_invvar[sec_inds[0]] == False: #### Already know if more than two equations are non invertible
    #                             raise ValueError("Secondary Equation's Secondary Variable is non-invertible\nPrimary:{}\nSecondary;{}".format(primary_surface,secondary_surface))
    #                     else: # sec_hasvar[sec_inds[1]] == True:
    #                         if sec_invvar[sec_inds[1]] == False: #### Already know if more than two equations are non invertible
    #                             raise ValueError("Secondary Equation's Secondary Variable is non-invertible\nPrimary:{}\nSecondary;{}".format(primary_surface,secondary_surface))
                        
    #                 elif (sec_invvar[prim_ind] == False): 
    #             else: # len(shared_vars) == 0:
    #                 raise ValueError("Equations share no variables. Either wrong symbols or a non-existent equation.")

    #             # if primary_surface.has(z) and secondary_surface.has(z):
    #             #     shared_vars.append(z)
    #             # if primary_surface.has(y) and secondary_surface.has(y):
    #             #     shared_vars.append(y)
    #             # if primary_surface.has(x) and secondary_surface.has(x):
    #             #     shared_vars.append(x)
    #             # if len(shared_vars) == 0:
    #             #     raise NameError("No shared cartesian variable between planes.")
    #             # else:
    #             #     var1_pass,var2_pass = [0,0]
    #             #     for i in range(len(shared_vars)):
    #             #         if shared_vars[i] == z:
    #             #             prim_var = z
    #             #             secondary_vars = (x,y)
    #             #         elif shared_vars[i] == y:
    #             #             prim_var = y
    #             #             secondary_vars = (x,z)
    #             #         elif shared_vars[i] == x:
    #             #             prim_var = x
    #             #             secondary_vars = (y,z)
    #             #         else:
    #             #             raise ValueError("Shared variable is not a cartesian variable.")
    #             #         visolate_prim = solve(primary_surface,shared_vars[i])
    #             #         visolate_sec = solve(secondary_surface,shared_vars[i])
    #             #         if (len(visolate_prim) == 0) or (len(visolate_sec) == 0):
    #             #             # if the PRIMARY variable can't be isolated (non-invertible dimension) -> Attempt next shared substitution -> ERROR
    #             #             continue
    #             #         else:
    #             #             # if PRIMARY variable can be isolated -> two equations equal to each other
    #             #             # z-plane & y-plane offset -> x=-y, x=(10-z)**1/(1.1) & x = t
    #             #             for j in range(2):
    #             #                 if secondary_vars[j] in shared_vars:
    #             #                     visolate_prim_2 = solve(primary_surface,secondary_vars[j])
    #             #                     visolate_sec_2 = solve(secondary_surface,secondary_vars[j])
    #             #                     if (len(visolate_prim_2) == 0) or (len(visolate_sec_2) == 0):
    #             #                         # if the SECONDARY variable can't be isolated (non-invertible dimension) -> Attempt next shared substitution -> ERROR
    #             #                         continue
    #             #                     else:
    #             #                         var2_pass = 1 # second var can be isolated
    #             #                         break
    #             #             var1_pass = 1
    #             #             break
    #             #     ############### This method requires invertibility for two variables
    #             #     if len(var1_pass) == 0:
    #             #         raise ValueError("No possible invertible equation configuration.")
    #             #     elif len(var2_pass) == 0:
    #             #         raise ValueError("No possible invertible equation configuration.")

    #             subbed_eq = 