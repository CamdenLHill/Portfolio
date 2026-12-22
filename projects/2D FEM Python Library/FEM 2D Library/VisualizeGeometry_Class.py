# MEEN-672: Volume Class
# 10_23_2026
# Camden L. Hill

import numpy as np
import matplotlib.pyplot as plt

class VisualizeGeometry:
    # (np.random.random(), np.random.random(), np.random.random())
    def __init__(self):
        init_arbit_statement = 1+1

    def init_surface_plt(self,surface_class=None):
        if surface_class != None:            # self.surface = surface_class
            self.l_cont_names_surface = surface_class.l_cont_names_surface
            self.l_disc_names_surface = surface_class.l_disc_names_surface
            self.lines = surface_class.lines
            self.s_coords = surface_class.s_coords
            self.xvals_vert = surface_class.xvals_vert
            self.yvals_vert = surface_class.yvals_vert

    def init_mesh_plt(self,mesh_class=None):
        if mesh_class != None:
            self.gmsh_element_connectivity = mesh_class.gmsh_element_connectivity
            self.gmsh_node_coord_dict = mesh_class.gmsh_node_coord_dict
            self.gmsh_linear_node_tags = mesh_class.gmsh_linear_node_tags
            if hasattr(mesh_class,"removed_elements"):
                self.removed_elements = mesh_class.removed_elements
            if hasattr(mesh_class,"x_displacements") or hasattr(mesh_class,"y_displacements") or hasattr(mesh_class,"total_displacements"):
                # self.node_names = mesh_class.node_names
                # self.node_to_ind = mesh_class.node_to_ind
                self.ordered_indices = [mesh_class.node_to_ind[int(name[1:])] for i,name in enumerate(mesh_class.node_names)]
                self.ordered_coords = np.array([self.gmsh_node_coord_dict[int(name[1:])] for i,name in enumerate(mesh_class.node_names)])[self.ordered_indices]
                self.x_displacements = mesh_class.x_displacements
                self.y_displacements = mesh_class.y_displacements
                self.total_displacements = mesh_class.total_displacements
                
            # self.gmsh_coordinate_connectivity = mesh_class.gmsh_coordinate_connectivity

    def mesh_contour_2D(self,x_disp_contour=None,y_disp_contour=None,total_disp_contour=None,displaced_points=None,disp_scale=1,avg_std_lims=None,overlay_points=None):
        if x_disp_contour != None:
            fig, ax = plt.subplots()
            if avg_std_lims != None:
                mean = np.mean(self.x_displacements)
                std = np.std(self.x_displacements)
                n_std = 3
                vmin = mean - n_std * std
                vmax = mean + n_std * std
                if vmin < np.min(self.x_displacements):
                    vmin = np.min(self.x_displacements)
                if vmax > np.max(self.x_displacements):
                    vmax = np.max(self.x_displacements)
                levels = np.linspace(vmin, vmax, 20)
            else:
                levels = 20
            contour = ax.tricontourf(self.ordered_coords[:,0],self.ordered_coords[:,1],self.x_displacements,levels=levels,cmap="inferno",extend='both')
            if overlay_points != None:
                scat = ax.scatter(self.ordered_coords[:,0],self.ordered_coords[:,1],c="green",s=20,label="Nodes")
            fig.colorbar(contour, ax=ax, label="X-Direction Displacement")
            ax.set_xlabel('X Axis')
            ax.set_ylabel('Y Axis')
            plt.title("Undeformed Object w/ Colored X-Displacement")
            fig.legend()
            plt.grid()
            plt.show()
        if y_disp_contour != None:
            fig, ax = plt.subplots()
            if avg_std_lims != None:
                mean = np.mean(self.y_displacements)
                std = np.std(self.y_displacements)
                n_std = 3
                vmin = mean - n_std * std
                vmax = mean + n_std * std
                if vmin < np.min(self.y_displacements):
                    vmin = np.min(self.y_displacements)
                if vmax > np.max(self.y_displacements):
                    vmax = np.max(self.y_displacements)
                levels = np.linspace(vmin, vmax, 20)
            else:
                levels = 20
            contour = ax.tricontourf(self.ordered_coords[:,0],self.ordered_coords[:,1],self.y_displacements,levels=levels,cmap="inferno",extend='both')
            if overlay_points != None:
                scat = ax.scatter(self.ordered_coords[:,0],self.ordered_coords[:,1],c="green",s=20,label="Nodes")
            fig.colorbar(contour, ax=ax, label="Y-Direction Displacement")
            ax.set_xlabel('X Axis')
            ax.set_ylabel('Y Axis')
            plt.title("Undeformed Object w/ Colored Y-Displacement")
            fig.legend()
            plt.grid()
            plt.show()
        if total_disp_contour != None:
            fig, ax = plt.subplots()
            if avg_std_lims != None:
                mean = np.mean(self.total_displacements)
                std = np.std(self.total_displacements)
                n_std = 3
                vmin = mean - n_std * std
                vmax = mean + n_std * std
                if vmin < np.min(self.total_displacements):
                    vmin = np.min(self.total_displacements)
                if vmax > np.max(self.total_displacements):
                    vmax = np.max(self.total_displacements)
                levels = np.linspace(vmin, vmax, 20)
            else:
                levels = 20
            contour = ax.tricontourf(self.ordered_coords[:,0],self.ordered_coords[:,1],self.total_displacements,levels=levels,cmap="inferno",extend='both')
            if overlay_points != None:
                scat = ax.scatter(self.ordered_coords[:,0],self.ordered_coords[:,1],c="green",s=20,label="Nodes")
            fig.colorbar(contour, ax=ax, label="Total Displacement")
            ax.set_xlabel('X Axis')
            ax.set_ylabel('Y Axis')
            plt.title("Undeformed Object w/ Colored Total Displacement")
            fig.legend()
            plt.grid()
            plt.show()
        if displaced_points != None:
            fig, ax = plt.subplots()
            scat = ax.scatter(self.ordered_coords[:,0]+(disp_scale*self.x_displacements),self.ordered_coords[:,1]+(disp_scale*self.y_displacements),c=self.total_displacements,cmap="inferno",s=20)
            ax.set_xlabel('X Axis')
            ax.set_ylabel('Y Axis')
            plt.title("Deformed Object w/ scaling Factor={}".format(disp_scale))
            plt.grid()
            plt.show()

    def mesh_plot_2D(self,gmsh_nodes=None,gmsh_nodal_connectivity=None,gmsh_removed_nodal_connect=None):
        fig, ax = plt.subplots()
        if gmsh_nodal_connectivity != None:
            e_shp1,e_shp2 = self.gmsh_element_connectivity.shape
            for i in range(e_shp1):
                coords = np.array([self.gmsh_node_coord_dict[self.gmsh_element_connectivity[i][j]] for j in range(e_shp2)])
                ax.plot(coords[:,0],coords[:,1],color="orange",linewidth=2,label="Removed Elements")
            if hasattr(self,"removed_elements") and (gmsh_removed_nodal_connect != None):
                e_shp1,e_shp2 = self.removed_elements.shape
                for i in range(e_shp1):
                    coords = np.array([self.gmsh_node_coord_dict[self.removed_elements[i][j]] for j in range(e_shp2)])
                    ax.plot(coords[:,0],coords[:,1],color="red",linewidth=1,label="Elements")
        if gmsh_nodes != None:
            coords = np.array([self.gmsh_node_coord_dict[i] for i in self.gmsh_linear_node_tags])
            # ax.scatter(coords[:,0],coords[:,1],c=coords[:,1],cmap="inferno",s=20)
            scat = ax.scatter(coords[:,0],coords[:,1],c="black",s=40,label="Nodes")
        ax.set_xlabel('X Axis')
        ax.set_ylabel('Y Axis')
        plt.title("Nodes & Elements")
        fig.legend()
        plt.grid()
        plt.show()

    def surface_plot_2D(self,n_lines,vertices=None,lines=None,ltypes=["Continuous","Discrete"],lcoords=None,scoords=None):
        fig, ax = plt.subplots()
        if lines != None:
            for i in ltypes:
                if i == "Continuous":
                    l_names = self.l_cont_names_surface
                    color = "blue"
                elif i == "Discrete":
                    l_names = self.l_disc_names_surface
                    color = "red"
                n_line_keys = list(n_lines.keys())
                for j in l_names:
                    line = self.lines[j]
                    if lcoords == None:
                        if j in n_line_keys:
                            n_l = n_lines[j]
                        else:
                            n_l = 31
                        uvals = np.linspace(line.u_start,line.u_end,n_l)
                        points = line.spline(uvals)
                        xvals,yvals = [points[0,:],points[1,:]]
                        #ax.scatter3D(xvals,yvals,zvals,c=yvals,cmap="inferno",s=20)
                        ax.plot(xvals,yvals,color=color,linewidth=2) # ,label="Boundary Lines"
                    else:
                        ax.scatter(line.coords[:,0],line.coords[:,1],c=line.coords[:,1],cmap="inferno",s=20)
        if scoords != None:
            scat = ax.scatter(self.s_coords[:,0], self.s_coords[:,1], c="purple",s=15,label="Internal Nodes")
        if vertices != None:
            scat = ax.scatter(self.xvals_vert, self.yvals_vert, c="black",s=40,label="External Nodes")# c=self.yvals_vert, cmap='viridis', s=40)
            # fig.colorbar(scat, ax=ax, label='Y Value')
        ax.set_xlabel('X Axis')
        ax.set_ylabel('Y Axis')
        ax.set_title('Point Cloud Handed to GMSH')
        fig.legend()
        # x_min,x_max,y_min,y_max,z_min,z_max = [self.surface.x_min,self.surface.x_max,self.surface.y_min,self.surface.y_max,self.surface.z_min,self.surface.z_max]
        # ax.set_xlim(left=x_min, right=x_max)#round(max(xvals_vert)+1))
        # ax.set_ylim(bottom=y_min, top=y_max)#round(max(yvals_vert)+1))
        plt.grid()
        plt.show()

    # def plot_2D(self,n_lines,vertices=None,lines=None,ltypes=["Continuous","Discrete"],lcoords=None,scoords=None):
    #     fig, ax = plt.subplots()
    #     if lines != None:
    #         for i in ltypes:
    #             if i == "Continuous":
    #                 l_names = self.surface.l_cont_names_surface
    #                 color = "blue"
    #             elif i == "Discrete":
    #                 l_names = self.surface.l_disc_names_surface
    #                 color = "red"
    #             n_line_keys = list(n_lines.keys())
    #             for j in l_names:
    #                 line = self.surface.lines[j]
    #                 if lcoords == None:
    #                     if j in n_line_keys:
    #                         n_l = n_lines[j]
    #                     else:
    #                         n_l = 31
    #                     uvals = np.linspace(line.u_start,line.u_end,n_l)
    #                     points = line.spline(uvals)
    #                     xvals,yvals = [points[0,:],points[1,:]]
    #                     #ax.scatter3D(xvals,yvals,zvals,c=yvals,cmap="inferno",s=20)
    #                     ax.plot(xvals,yvals,color=color,linewidth=2)
    #                 else:
    #                     ax.scatter(line.coords[:,0],line.coords[:,1],c=line.coords[:,1],cmap="inferno",s=20)
    #     if scoords != None:
    #         scat = ax.scatter(self.surface.s_coords[:,0], self.surface.s_coords[:,1], c="purple",s=15)
    #     if vertices != None:
    #         scat = ax.scatter(self.surface.xvals_vert, self.surface.yvals_vert, c="black",s=40)# c=self.surface.yvals_vert, cmap='viridis', s=40)
    #         # fig.colorbar(scat, ax=ax, label='Y Value')
    #     ax.set_xlabel('X Axis')
    #     ax.set_ylabel('Y Axis')
    #     ax.set_title('3D Scatter Plot')
    #     # x_min,x_max,y_min,y_max,z_min,z_max = [self.surface.x_min,self.surface.x_max,self.surface.y_min,self.surface.y_max,self.surface.z_min,self.surface.z_max]
    #     # ax.set_xlim(left=x_min, right=x_max)#round(max(xvals_vert)+1))
    #     # ax.set_ylim(bottom=y_min, top=y_max)#round(max(yvals_vert)+1))
    #     plt.grid()
    #     plt.show()