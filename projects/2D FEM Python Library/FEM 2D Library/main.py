# MEEN-672: Final Project 2D FEM
# 10_27_2026
# Camden L. Hill

from sympy import symbols,cos,sin
import numpy as np

from Mesh_Class import Mesh
from Surface_Class import Surface
from VisualizeGeometry_Class import VisualizeGeometry

from pathlib import Path
import csv
# from time import perf_counter

csv.field_size_limit(100*131072)

SCRIPT_DIR = Path(__file__).resolve().parent / "Output_Files"
if not SCRIPT_DIR.is_dir():
    SCRIPT_DIR.mkdir(parents=True, exist_ok=True)
    # print("The directory exists.")

x,y = symbols("x y")# ,real=True)

pinball_scale_factor = 0.1 # describes the pinball radius relative to full geometry's bounding box. (Not full proof but reasonable)
spline_points = [("L5",30,3)] # (id,points_initial_fit,n_spline_refits) points to make up parametric spline (Default: 20)

initial_expected_domain = [(0,20),(0,20)]

line_equations = [  x, # x-line
                    y, # y-line
                    (x**1) - 12,# (x**1) - 12, # (x**1) - (y**0.1) - 12, # x-line offset
                    (y**1) - 9,# (y**1) - 9, # (y**1) - (x**0.1) - 9, # y-line offset
                    (((x-6)**2)/3) + (((y-4)**2)/3) - 1 # (((x-6)**2)/9) + (((y-4)**2)/4) - 1 # elliptical hole plane
                    ]

#### Enclosure group zero must always be the outside boundary (for gmsh)
line_enclosure_group = ["0","0","0","0","1"] #### strings so hashable for dict# line_bound_type=["Boundary","Boundary","Boundary","Boundary","Interior"]

line_vertex_intersections = [("L1","L2",1),("L1","L4",1),("L2","L3",1),("L3","L4",1),("L5",1)]

cut_extrude_grouping = {"0":True,"1":True} # True=extrude, False=cut

line_normal_directions = [("L3",False),("L4",False),
                          ("L5",True)]

#### Play around with these numbers if mesh fails to generate
linear_density = 32 # 32 # approximate number of points in each direction
density_type = [1,1.5] # (0,+inf] specifies directional point density
randomness = 0.006 # 0.008 isn't a bad value

points_on_line_specification = [("L3",30),("L5",100)]

remove_angles = [("L5",np.cos(12*(np.pi/180)))]

EBCs = [("L1",(0,0))] # meters

NBCs = [("L3",(5000,5000))] # N/m^2 (assume N/m from t cancellation) #### Only takes constant traction because scope of project is already massive

thickness = 0.1

elastic_modulus,poisson = [2e11,0.3]

#### Test of gmsh and spline enclosure algorithm ## Test of spline interpolation, newton-raphson, and complexity.
spline_points = [("L5",30,4)] # ("L1",20,2),
line_equations = [  x, # x-line
                    y, # y-line
                    (x**1) - 12,# (x**1) - 12, # (x**1) - (y**0.1) - 12, # x-line offset
                    (y**1) - 9,# (y**1) - 9, # (y**1) - (x**0.1) - 9, # y-line offset
                    (((x-6)**2)/16) + (((y-3)**2)/4) - 1,
                    # (((x-6)**2)/16) + (((y-2.25)**2)/4) - 1, # (((x-6)**2)/9) + (((y-4)**2)/4) - 1 # elliptical hole plane
                    (x**1) - 1, #### creates small enlcosed box inside of domain
                    (y**1) - 6,
                    (x**1) - 11,
                    (y**1) - 8]

initial_expected_domain = [(0,20),(0,20)]

line_enclosure_group = ["0","0","0","0","1","2","2","2","2"] #### strings so hashable for dict# line_bound_type=["Boundary","Boundary","Boundary","Boundary","Interior"]

line_vertex_intersections = [("L1","L2",1),("L1","L4",1),("L2","L3",1),("L3","L4",1),
                             ("L5",1), # ("L5","L6",2),
                             ("L6","L7",1),("L6","L9",1),("L7","L8",1),("L8","L9",1)]

cut_extrude_grouping = {"0":True,"1":True,"2":False} # True=extrude, False=cut

line_normal_directions = [("L3",False),("L4",False),
                          ("L5",True),# ("L6",True),
                          ("L6",True),("L7",True),("L8",False),("L9",False)] # [("L1",1),("L2",1),("L3",-1),("L4",-1),("L5",1)]

test_surface = Surface([x,y],line_equations,initial_expected_domain,line_enclosure_group,SCRIPT_DIR)
test_surface.generate_all_intercept_vertices(line_vertex_intersections,save_state="yes")
test_surface.generate_all_lines(pinball_scale_factor,spline_points,save_state="yes") # save state equals no for troubleshooting
test_surface.create_surface_mesh(linear_density,line_normal_directions,cut_extrude_grouping,density_type,randomness,save_state="yes")
test_visual = VisualizeGeometry()
# test_visual.init_surface_plt(surface_class=test_surface)
# test_visual.surface_plot_2D(vertices="yes",
#                     lines="yes",
#                     n_lines={"L5":200,"L6":200}, # n_lines=None
#                     ltypes=["Continuous","Discrete"],
#                     lcoords= None, #  None"yes"Must = None bc Volume class currently doesn't retain points since spline working correctly
#                     scoords= "yes",
#                     )
mesh = Mesh(test_surface,SCRIPT_DIR)
del test_surface
mesh.gmsh_nodal_mesh(points_on_line_specification,save_state="yes")
# test_visual.init_mesh_plt(mesh_class=mesh)
# test_visual.mesh_plot_2D(gmsh_nodes="yes",
#                          gmsh_nodal_connectivity="yes",
#                            gmsh_removed_nodal_connect=None)
mesh.gmsh_fix_bounds(remove_angles,save_state="yes")
# test_visual.init_mesh_plt(mesh_class=mesh)
# test_visual.mesh_plot_2D(gmsh_nodes="yes",
#                          gmsh_nodal_connectivity="yes",
#                          gmsh_removed_nodal_connect="yes")# "yes")
mesh.stiffness_force_assembly(thickness,elastic_modulus,poisson,EBCs,NBCs,save_state="no")
test_visual.init_mesh_plt(mesh_class=mesh)
test_visual.mesh_contour_2D(x_disp_contour="yes",
                            y_disp_contour="yes",
                            total_disp_contour="yes",
                            displaced_points="yes",
                            disp_scale=4e5,
                            avg_std_lims="yes",
                            overlay_points="yes")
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

#### What I would do if I had to start over or had more time:

# Use 3D Bisection Method instead of Newton-Raphson
# Write parametrization for planes that can be inverted in addition to other numerical methods
# Architect the classes differently
# Write a more robust line solver.
# Make an initial bounding mesh, create all cuts and extrudes, and initial bounding mesh to line segments to create true lines before moving forward.