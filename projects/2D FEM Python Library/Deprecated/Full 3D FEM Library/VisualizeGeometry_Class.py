# MEEN-672: Volume Class
# 10_23_2026
# Camden L. Hill

import numpy as np
import matplotlib.pyplot as plt

class VisualizeGeometry:
    # (np.random.random(), np.random.random(), np.random.random())
    def __init__(self,volume_class):
        self.volume = volume_class

    def plot_3D(self,vertices=None,lines=None,surfaces=None,volume=None,n_lines=21,ltypes=["Continuous","Cross Discrete","Edge Discrete"],lcoords=None,scoords=None):
        fig = plt.figure()
        ax = fig.add_subplot(projection="3d")
        if surfaces != None:
            for i in ltypes:
                if i == "Continuous":
                    l_names = self.volume.l_cont_names_volume
                    color = "green"
                elif i == "Cross Discrete":
                    l_names = self.volume.l_cross_names_volume
                    color = "blue"
                elif i == "Edge Discrete": 
                    l_names = self.volume.l_edge_names_volume
                    color = "red"
                for j in l_names:
                    line = self.volume.lines_volume[j]
                    if lcoords == None:
                        uvals = np.linspace(line.u_start,line.u_end,n_lines)
                        points = line.spline(uvals)
                        xvals,yvals,zvals = [points[0,:],points[1,:],points[2,:]]
                        #ax.scatter3D(xvals,yvals,zvals,c=yvals,cmap="inferno",s=20)
                        ax.plot3D(xvals,yvals,zvals,color=color,linewidth=2)
                    else:
                        ax.scatter3D(line.point_coords[:,0],line.point_coords[:,1],line.point_coords[:,2],c=line.point_coords[:,1],cmap="inferno",s=20)
        if lines != None:
            for i in ltypes:
                if i == "Continuous":
                    l_names = self.volume.l_cont_names_volume
                    color = "green"
                elif i == "Cross Discrete":
                    l_names = self.volume.l_cross_names_volume
                    color = "blue"
                elif i == "Edge Discrete": 
                    l_names = self.volume.l_edge_names_volume
                    color = "red"
                for j in l_names:
                    line = self.volume.lines_volume[j]
                    if lcoords == None:
                        uvals = np.linspace(line.u_start,line.u_end,n_lines)
                        points = line.spline(uvals)
                        xvals,yvals,zvals = [points[0,:],points[1,:],points[2,:]]
                        #ax.scatter3D(xvals,yvals,zvals,c=yvals,cmap="inferno",s=20)
                        ax.plot3D(xvals,yvals,zvals,color=color,linewidth=2)
                    else:
                        ax.scatter3D(line.point_coords[:,0],line.point_coords[:,1],line.point_coords[:,2],c=line.point_coords[:,1],cmap="inferno",s=20)
        if vertices != None:
            scat = ax.scatter3D(self.volume.xvals_vert, self.volume.yvals_vert,self.volume.zvals_vert, c="black",s=40)# c=self.volume.yvals_vert, cmap='viridis', s=40)
            fig.colorbar(scat, ax=ax, label='Z Value')
        ax.set_xlabel('X Axis')
        ax.set_ylabel('Y Axis')
        ax.set_zlabel('Z Axis')
        ax.set_title('3D Scatter Plot')
        # x_min,x_max,y_min,y_max,z_min,z_max = [self.volume.x_min,self.volume.x_max,self.volume.y_min,self.volume.y_max,self.volume.z_min,self.volume.z_max]
        # ax.set_xlim(left=x_min, right=x_max)#round(max(xvals_vert)+1))
        # ax.set_ylim(bottom=y_min, top=y_max)#round(max(yvals_vert)+1))
        # ax.set_zlim(bottom=z_min, top=z_max)#round(max(zvals_vert)+1))
        plt.show()