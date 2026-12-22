# Camden Hill
# 9_28_2026
# FEM for an axial bar

import numpy as np
import matplotlib.pyplot as plt
from sympy import symbols,lambdify,simplify,Matrix,zeros,integrate,solve,Eq,sympify,S,solveset,expand,log # ,ones,

class FEM:
    def __init__(self,spacial_domain):# ,t,h1,h2,L,q_0,E,A,q):# ,dA1,dq1):
        self.x = symbols("x",real=True) # physical coordinate location in x-plane
        self.y = symbols("y",real=True) # physical coordinate location in y-plane
        self.z = symbols("z",real=True) # physical coordinate location in z-plane
        self.spacial_domain = spacial_domain # [(_,_),(_,_),(_,_)] # min to max format
        # self.t = t
        # self.h1 = h1
        # self.h2 = h2
        # self.L = L
        # self.q_0 = q_0
        # self.E = sympify(E)
        # self.A = sympify(A)
        # self.q = sympify(q)
        # self.E_lam = lambdify(self.x,E) # These are for analytial comparison after the FEM
        # self.A_lam = lambdify(self.x,A)
        # self.q_lam = lambdify(self.x,q)
        # self.dA1 = dA1
        # self.dq1 = dq1

    # def analytical_solution(self):
    #     c1,c2 = symbols("c1 c2",real=True)
    #     du_dx = ((c1 - integrate(self.q,self.x)) / (self.E * self.A))
    #     eq1 = Eq((c1-(integrate(self.q,self.x))).subs(self.x,self.EBCs[0][0]),self.EBCs[0][1])
    #     c1_sol = solve(eq1,c1,force=True)[0]
    #     du_dx = du_dx.subs(c1,c1_sol)
    #     # du_dx = expand(du_dx).as_expr()
    #     # du_dx_num,du_dx_denom = du_dx.as_numer_denom()
    #     # du_dx_num,du_dx_denom = [-1*du_dx_num,-1*du_dx_denom]
    #     # du_dx = du_dx_num/du_dx_denom
    #     ux = (integrate(du_dx,self.x) + c2).replace(log, lambda arg: log(-arg))
    #     eq2 = Eq(ux.subs(self.x,self.NBCs[0][0]),self.NBCs[0][1])
    #     c2_sol = solve(eq2,c2,force=True)[0]
    #     ux = ux.subs(c2,c2_sol)
    #     # solutions = solve((eq1,eq2),(c1,c2),force=True) # solveset((eq1,eq2),(c1,c2),domain=S.Reals) solve((eq1,eq2),(c1,c2),force=True)
    #     # ux,du_dx = [ux.subs(solutions),du_dx.subs(solutions)]
    #     self.ux = lambdify(self.x,ux)#ux)
    #     self.du_dx = lambdify(self.x,du_dx)#du_dx)

    def plot_analytical(self,x1,x2,points=101,label="yes",lw=4,color=None):
        if color == None:
            color = (np.random.random(), np.random.random(), np.random.random())
        if label == "yes":
            label = "Analytical u(x)"
        else:
            label = None
        xvals = np.linspace(x1,x2,points)
        yvals = [self.ux(i) for i in xvals]
        # print("Sympy analytical solution",xvals,yvals)
        plt.plot(xvals,yvals,lw=lw,color=color,label=label)

    def plot_numerical(self,data="elements",label="yes",color=None):
        if color == None:
            color = (np.random.random(), np.random.random(), np.random.random())
        if label == "yes":
            label = "ne,shp:({},{})".format(self.n_elm,self.shp_order)
        else:
            label = None
        if data == "elements":
            plt.plot(self.meshe,self.disp_elm,color=color,label=label)
        else:
            plt.plot(self.meshn,self.disp_nodal,color=color,label=label)

    def provide_bcs_and_loads(self,EBCs,NBCs):
        # n_point_bcs,n_line_bcs,n_plane_bcs = [0,0,0]
        point_bcs,line_bcs,plane_bcs = [[],[],[]]
        dimensions = 0
        min_dims = [0,0,0]
        max_dims = [0,0,0]
        combined_BCs = EBCs + NBCs
        # n_combined_BCs = len(combined_BCs)
        int_mask = [0,0,0]
        eq_mask = [0,0,0]
        for i,j in enumerate(combined_BCs):
            for k in range(3):
                if j[0][k] != 0:
                    if (type(j[0][k]) == "int") or (type(j[0][k]) == "float"):
                        if j[0][k] < min_dims[k]:
                            min_dims[k] = j[0][k]
                        elif j[0][k] > max_dims[k]:
                            max_dims[k] = j[0][k]
                        int_mask[k] += 1
                    else:
                        eq_mask[k] += 1
            n_int,n_eq = [sum(int_mask),sum(eq_mask)]
            # if n_eq < 2: # not a plane
            if n_eq < 1: # not a line
                point_bcs.append(j)
                # n_point_bcs += 1
            elif  n_eq < 2:
                line_bcs.append(j)
                # n_line_bcs += 1
            else:
                plane_bcs.append(j)
                # n_plane_bcs += 1
            if dimensions > (n_int + n_eq): # assigns dimension of problem
                dimensions = n_int + n_eq
        n_domain_dimensions = sum([0 if i[0] == i[1] else 1 for i in self.spacial_domain])
        if n_domain_dimensions == dimensions:
            raise ValueError("Number of spacial dimensions doesn't align with BC dimensions")
        for i in range(n_domain_dimensions):
            if self.spacial_domain[i] < min_dims[i]:
                min_dims[i] = j[i]
            elif self.spacial_domain[i] > max_dims[i]:
                max_dims[i] = j[i]
        self.min_dims = min_dims
        self.max_dims = max_dims
        self.point_BCs = point_bcs
        self.line_BCs = point_bcs
        self.plane_BCs = point_bcs
        # self.EBCs = EBCs
        # self.NBCs = NBCs

    def assemble_mesh(self,n_x,n_y,n_z,n_symbolic_elements=None):
        xvals = np.linspace(self.min_dims[0], self.max_dims[0], n_x + 1) # creates the traditional evenly spaced mesh in x
        yvals = np.linspace(self.min_dims[1], self.max_dims[1], n_y + 1) # creates the traditional evenly spaced mesh in y
        zvals = np.linspace(self.min_dims[2], self.max_dims[2], n_z + 1) # creates the traditional evenly spaced mesh in z
        # create nodes
        nodes = []
        for i in xvals:
            for j in yvals:
                for k in zvals:
                    nodes.append((i,j,k))
        # if n_symbolic_elements == None:
            # for i in ([self.line_BCs,self.plane_BCs])
            # for i in self.
        self.n_nodes

        # This section of code then adds in the unique locations of boundary conditions
        for xp,_ in self.EBCs + self.NBCs:
            if xp < 0.0 or xp > L:
                raise ValueError("BC or load outside bar")
            points.append(xp)
        self.meshe = np.array(sorted(set(points)))
        self.n_elm = len(self.meshe) - 1
        # self.n_ele_global = len(self.meshe)
        nodes = np.linspace(self.meshe[0],self.meshe[1],self.shp_order+1,dtype="float")
        for i in range(1,self.n_elm):
            nodes = np.concatenate((nodes,np.linspace(self.meshe[i],self.meshe[i+1],self.shp_order+1,dtype="float")[1:]),axis=0)
        self.meshn = nodes
        self.n_nodes = len(nodes)

    def lambdify_shp(self):
        """
        shp_ord = 1: linear,     2 nodes
        shp_ord = 2: quadratic,  3 nodes
        shp_ord = 3: cubic,      4 nodes
        shp_ord = n: Should hopefully work for all orders of shape functions
        N  : shape function as a function of x
        dN : shape function derivatives as a function of x
        """
        self.xgl = symbols("xgl")
        if self.shp_order < 1:
            raise ValueError("The shape function order must be >= 1")
        n_nodes = self.shp_order + 1
        nodes_basis = np.linspace(-1,1,n_nodes)

        #### Creates the shape functions and their derivatives symbolically
        shp_vect = []
        for i in range(n_nodes):
            val_temp = 1
            for j in range(n_nodes):
                if i != j:
                    val_temp *= (self.xgl - nodes_basis[j]) / (nodes_basis[i] - nodes_basis[j])
            shp_vect.append(val_temp)
        dshp_vect = [N_val.diff(self.xgl) for N_val in shp_vect]
        # lambda equations for shape functions and their derivatives
        self.N = Matrix(shp_vect) # renamed to N for simplicity and convention
        self.dN = Matrix(dshp_vect)
        self.N_lam = lambdify((self.xgl),shp_vect, modules="numpy") # np.array(shp_vect, dtype=object)
        self.dN_lam = lambdify((self.xgl),dshp_vect, modules="numpy")

    def lambdify_local_stiffness_gauss_legendre(self):
        #### This section now takes the shape functions and applies gauss-legendre integration each element of the matrix
        #### assembled by multiplying the dN.T by dN, and E(x) * A(x).
        # creates the symbols required for the legendre integral
        nodes_per_element = self.shp_order + 1
        x_phys = Matrix(symbols(f"x0:{nodes_per_element}")) # x0,x1,x2: one for each value n_nodes
        self.x_phys = list(x_phys)
        # Creates the Jacobian and maps physical coords to basis space
        x_mapped = (self.N.T * x_phys)[0]
        J = (self.dN.T @ x_phys)[0]
        # gets gauss legendre weights
        # B vector: gives the shape function at each node in matrix form
        B = self.dN / J
        # now the gauss-legendre points
        xgl_points, ws = np.polynomial.legendre.leggauss(self.n_gauss)
        # creating the empty local stiffness matrix
        K_local = zeros(nodes_per_element,nodes_per_element)
        # localizing the area and stiffness equations at the gauss points
        for x_lg,w_g in zip(xgl_points,ws):
            x_gauss = x_mapped.subs(self.xgl,x_lg)
            Bsubbed = B.subs(self.xgl,x_lg)
            K_local += (Bsubbed * self.E.subs(self.x,x_gauss) * self.A.subs(self.x,x_gauss) * Bsubbed.T * J.subs(self.xgl,x_lg) * w_g)
        self.K_local_sym = simplify(K_local)
        self.K_local = lambdify(list(x_phys),self.K_local_sym,modules="numpy")

    def lambdify_local_force(self):
        # x1,x2 = symbols("x1 x2")
        # x_phys = 0.5*((x2 + x1)+(self.xgl*(x2-x1)))
        # J = 0.5*(x2-x1)
        x_phys = Matrix(symbols(f"x0:{self.shp_order+1}")) 
        x_mapped = (self.N.T * x_phys)[0]
        J = (self.dN.T @ x_phys)[0]
        q_gl = self.q.subs(self.x,x_mapped) # x_phys
        F_local = zeros(self.shp_order+1,1)
        for i in range(self.shp_order+1):
            F_local[i] = integrate(self.N[i]*q_gl*J,(self.xgl,-1,1))
        self.F_local = lambdify(self.x_phys,F_local,modules="numpy")

    def prep_model(self,n_elements,shp_order=1,n_gauss=3):
        self.n_elm = n_elements
        self.shp_order = shp_order
        self.n_gauss = n_gauss
        self.assemble_mesh()
        self.lambdify_shp()
        self.lambdify_local_stiffness_gauss_legendre()
        self.lambdify_local_force()
        # print()

    def stiffness_matrix_assembly(self):
        K = np.zeros((self.n_nodes, self.n_nodes))
        for i in range(self.n_elm):
            ind1 = i*self.shp_order
            ind2 = ind1 + self.shp_order + 1
            # print((ind1,ind2))
            K[ind1:ind2,ind1:ind2] += self.K_local(*self.meshn[ind1:ind2])
        self.K_matrix = K

    def force_vector_assembly(self):
        F = np.zeros((self.n_nodes,1))
        for i in self.EBCs:
            for j in range(self.n_elm+1):
                if i[0] == self.meshe[j]:
                    F[j*self.shp_order,0] = i[1]
                    break
        for i in range(self.n_elm):
            ind1 = i*self.shp_order
            ind2 = ind1 + self.shp_order + 1
            F[ind1:ind2] += self.F_local(*self.meshn[ind1:ind2])
        self.F_vector = F
        
    def assemble_model(self):
        self.stiffness_matrix_assembly()
        self.force_vector_assembly()
        # print()

    def solve_model(self):
        NBCs = np.zeros((self.n_nodes))
        disp_mask_known = np.zeros((self.n_nodes),dtype="bool")
        for i in self.NBCs:
            for j in range(self.n_elm):
                if i[0] == self.meshe[j]:
                    NBCs[j*self.shp_order] = i[1]
                    disp_mask_known[j*self.shp_order] = True
                    break
        disp_mask_unknown = ~disp_mask_known
        K_unknown = self.K_matrix[np.ix_(disp_mask_unknown,disp_mask_unknown)] # np.ix_ creates a mesh to slice rows,columns, etc 
        K_known = self.K_matrix[np.ix_(disp_mask_unknown,disp_mask_known)]
        x_vect_known = NBCs[disp_mask_known]
        F_unknown = self.F_vector[disp_mask_unknown,0]
        F_known = F_unknown - (K_known @ x_vect_known)
        displacements_unknown = np.linalg.solve(K_unknown,F_known)
        NBCs[disp_mask_unknown] = displacements_unknown
        self.disp_nodal = NBCs
        self.disp_elm = NBCs[::self.shp_order] # basically says every 2 or 3 depending on number of nodes

t,h1,h2,L,q_0 = [0.1,0.125,0.1,1,225000] # 7e10
num_elmnts = 2
shp_ord = 2 # 1 = linear, 2 = quadratic, 3 = cubic
n_gauss = 3

# A = lambda x: (2*t) * (h1 + (((h2-h1)/L)*x))
# q = lambda x: q_0/L

# # integrals of the variable area and distributed load
# dA1 = lambda x1,x2: (2*t) * ((h1*(x2-x1)) + (((h2-h1)/L)*0.5*((x2**2)-(x1**2))))
# dq1 = lambda x1,x2: (q_0/L) * (x2-x1)
x,y,z = symbols("x y z",real=True) # needs to be the same as the symbols used in the class. Otherwise breaks

# E = Function("E")(x)
# E = 7e10 # E.subs(E,7e10)
# A = (2*t) * (h1 + (((h2-h1)/L)*x))
# q = q_0/L
spacial_domain = [(0,1),(0,1),(0,0)]
NBCs = []
EBCs = [((0,y,0), 273.15+25),((1,y,0), 273.15+75),((x,0,0), 273.15+100),((x,1,0), 273.15+100)] # Essential Boundary Conditions (EBCs) (Dirichlet) in 3D space

quad_case = FEM(t,h1,h2,L,q_0,E,A,q)
quad_case.provide_bcs_and_loads(NBCs,EBCs)
quad_case.prep_model(num_elmnts,shp_ord,n_gauss)
quad_case.assemble_model()
quad_case.solve_model()
quad_case.analytical_solution()

xvals = np.linspace(0,L,101)
c1 = (2*EBCs[0][1]*E*t*h2)+q_0
c2 = ((q_0/(2*E*t))*(L/((h2-h1)**2))*(h1-(h1*np.log(h1))))-((c1/(2*E*t))*(L/(h2-h1))*np.log(h1))
# print(c1)
# print(c2)
yvals = [(1/(2*E*t))*(((((L*(EBCs[0][1]+q_0))/(h2-h1))+((L*q_0*h1)/(((h2-h1)**2))))*np.log(1+((i*(h2-h1))/(L*h1)))) - ((q_0*i)/(h2-h1))) for i in xvals]
# print("By-Hand analytical solution",xvals,yvals)
# print("Numerical solution",quad_case.meshe,quad_case.disp_elm)
plt.plot(xvals,yvals,lw=4,color="blue",label="Hand-Calc u(x)")

quad_case.plot_analytical(0,L,lw=3,color="red")
quad_case.plot_numerical(data="nodal",color="orange")

num_elmnts = 4
shp_ord = 1
linear_case = FEM(x,t,h1,h2,L,q_0,E,A,q)
linear_case.provide_bcs_and_loads(EBCs,NBCs)
linear_case.prep_model(num_elmnts,shp_ord,n_gauss)
linear_case.assemble_model()
linear_case.solve_model()
linear_case.plot_numerical(data="elements",color="green")

plt.xlabel("X-Distance")
plt.ylabel("Displacement u(x)")
plt.title("Displacement of the Bar as a Function of X")
plt.grid()
plt.legend()
plt.show()

print(quad_case.meshn,quad_case.disp_nodal)
print(linear_case.meshe,linear_case.disp_elm)
print()