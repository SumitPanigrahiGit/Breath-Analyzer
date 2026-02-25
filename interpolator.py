"""
Spatial Interpolation for creating pollution heatmaps
"""

import numpy as np  #type:ignore
import pandas as pd  #type:ignore
from scipy.interpolate import Rbf, griddata  #type:ignore

class SpatialInterpolator:
    """Creates pollution heatmaps using interpolation"""
    
    def __init__(self, method='rbf'):
        self.method = method
        self.interpolator = None
        self.points = None
        self.values = None
        self.bounds = None
    
    def fit(self, stations_data):
        """Fit interpolator to station data"""
        
        self.points = stations_data[['latitude', 'longitude']].values
        self.values = stations_data['pm25'].values
        
        self.bounds = (
            self.points[:, 0].min() - 0.2,
            self.points[:, 0].max() + 0.2,
            self.points[:, 1].min() - 0.2,
            self.points[:, 1].max() + 0.2
        )
        
        if self.method == 'rbf':
            self.interpolator = Rbf(
                self.points[:, 0], self.points[:, 1], self.values,
                function='multiquadric',
                smooth=0.1
            )
        
        return self
    
    def predict_grid(self, resolution=50):
        """Create prediction grid for heatmap"""
        
        if self.bounds is None:
            raise ValueError("Interpolator not fitted")
        
        lat_min, lat_max, lon_min, lon_max = self.bounds
        
        lat_grid = np.linspace(lat_min, lat_max, resolution)
        lon_grid = np.linspace(lon_min, lon_max, resolution)
        
        grid_lats, grid_lons = np.meshgrid(lat_grid, lon_grid)
        
        if self.method == 'rbf' and self.interpolator:
            grid_values = self.interpolator(grid_lats, grid_lons)
        else:
            # Fallback to nearest neighbor
            grid_points = np.column_stack([grid_lats.ravel(), grid_lons.ravel()])
            grid_values = griddata(
                self.points, self.values, grid_points, 
                method='linear', fill_value=np.mean(self.values)
            )
            grid_values = grid_values.reshape(grid_lats.shape)
        
        return grid_lats, grid_lons, grid_values