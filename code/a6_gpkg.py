import json,rasterio,geopandas as gpd
from rasterio.warp import transform_bounds
from shapely.geometry import box
exec(open('../code/tiles.py').read().split('\n')[6]) 
exec(open('../code/tiles.py').read().split('\n')[7])
nm=dict(F='1 farm, green, water',S='2 sand fill, bare',P='3 plots or roads laid out',D='4 partly built',B='5 built-up',X='cannot tell')
T=json.load(open('tiles.json'));L=json.load(open('labels.json'));O={}
for n,f in S.items():
  with rasterio.open(D+f+'.tif') as s:q=transform_bounds(s.crs,'EPSG:32646',*s.bounds);O[n]=(q[0],q[3])
k=K*PX
g=gpd.GeoDataFrame([dict(id=t['id'],image=t['site'],stage_draft=nm[l],stage_checked='',note='',geometry=box(O[t['site']][0]+t['col']*k,O[t['site']][1]-(t['row']+1)*k,O[t['site']][0]+(t['col']+1)*k,O[t['site']][1]-t['row']*k)) for t,l in zip(T,L)],crs=32646)
g.to_file('stage_squares.gpkg',driver='GPKG');print(len(g),g.area.describe()[['min','max']].tolist(),g.to_crs(4326).total_bounds)
